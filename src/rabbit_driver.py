"""
RabbitMQ driver module with both real and readonly implementations.

This module provides a unified RabbitMQ client that always connects to a
real RabbitMQ server. In readonly mode (DEBUG env var or readonly=True)
reads are non-destructive: a message is taken one at a time and put back
into the queue (the queue is never drained), while writes go to internal
storage so the server remains unchanged.
The read has two modes: the PULL path (receive_json(blocking=False) - a
non-blocking basic.get that returns on an empty queue) and the BLOCKING
push-consumer path (receive_json(blocking=True), production mode only -
the broker's basic.consume delivers the next message the moment it
arrives, so the receive hangs on the read queue until woken by the push;
wait_timeout=None hangs indefinitely (the permanent agents), and
wait_timeout=X bounds the idle wait for the caller's periodic tick
(the monitor's chart re-render)).

ALL read operations use ENFORCED MANUAL (deferred) acknowledgment - there
is no automatic-ack option: receive_json() ALWAYS pulls a message WITHOUT
acknowledging it; the message then stays unacknowledged at the broker (held
by this worker - the channel is limited to exactly one in-flight message via
basic.qos prefetch_count=1) until the processing of its payload has
completed and the worker settles it with ack_pending() or requeue_pending().
In production mode ack_pending() consumes the message (removes it from the
queue) and requeue_pending() puts it back for reprocessing. In readonly
mode BOTH settle calls are non-destructive: the message is put back onto the
head of the queue (reject with requeue), so the queue is never drained. If
a worker crashes before settling the message, the broker requeues it for
another worker instead of losing it. Many workers of the same consumer group
may run in parallel: a busy worker holds its single in-flight message while
idle workers pick up the next ones. The AMQP heartbeat is configured at the
broker/docker level (the client no longer tunes it): the broker only times
out a truly frozen worker, whose in-flight message is requeued and the
channel is re-opened on the next pull. In addition,
publish_and_ack_json() settles the in-flight message in the SAME AMQP
transaction as the publish of the result: the commit makes the output
message visible and consumes the input atomically, and a failure/crash
before the commit rolls both back (the input is requeued), so the result is
never published twice for a single input message.
NOTE: AMQP transaction mode is STICKY per channel - a channel that ever
ran publish_and_ack_json() stays transactional until it is closed (AMQP
0-9-1 has no way to leave the mode, and a commit does not exit it: the
next command simply starts a fresh implicit transaction). A plain
ack/reject sent on such a channel would be buffered in an open,
never-committed transaction: it would never take effect, the message
would stay unacknowledged, the channel's single prefetch slot would stay
occupied and the push consumer would starve (the receive hangs forever).
Every settle (ack_pending() / requeue_pending()) is therefore wrapped in
its own transaction (tx.commit on exit - a no-op re-entry on a channel
that is not transactional yet): every settle takes effect immediately
and flushes anything else buffered on the channel (e.g. a monitor event
published moments before the settle).

Usage:
    # Production (default)
    rabbit_client = RabbitMQClient(host="localhost", port=5672, vhost="/")

    # Readonly mode
    rabbit_client = RabbitMQClient(readonly=True)

    # Or use environment variable DEBUG
    import os
    os.environ['DEBUG'] = 'true'  # Will automatically enable readonly mode
"""

import asyncio
import logging
import json
import os
from typing import Optional, List, Tuple, Dict, Any, AsyncIterator
from collections import deque
import aio_pika
from aio_pika.transaction import Transaction
#from aio_pika.exceptions import QueueEmpty, ChannelNotFoundEntity, AMQPChannelError

logger = logging.getLogger(__name__)
logger.propagate = False
logger.handlers.clear()
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('(%(funcName)s:%(lineno)d) %(message)s')
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


# --- The pipeline's RabbitMQ queues (provisioned by docker/init_rabbitmq.sh) --
# The broker's init script declares the durable queues below (vhost "/") and
# a dedicated per-role user with strict read/write scopes:
#
#   ${USERNAME}_crawler  - write: crawler_json_queue, monitor_json_queue
#   ${USERNAME}_scrapper - read:  crawler_json_queue;
#                          write: scrapper_json_queue, monitor_json_queue
#   ${USERNAME}_ragger   - read:  scrapper_json_queue;
#                          write: monitor_json_queue
#   ${USERNAME}_monitor  - read:  monitor_json_queue
#
# The role users' credentials are composed from the per-user app.conf base
# pair by app_conf.read_app_credentials(service=<role>).
#
# ToDo: the pipeline queue names below are hardcoded - move them into
# ~/app.conf one day (per-user configuration).
CRAWLER_JSON_QUEUE = "crawler_json_queue"    # crawler -> scrapper: raw-HTML file references
SCRAPPER_JSON_QUEUE = "scrapper_json_queue"  # scrapper -> ragger: processed stories
MONITOR_JSON_QUEUE = "monitor_json_queue"    # all agents -> monitor: terminal document events + the crawler run summaries
# The broker's role-user names (the suffixes of the credentials composed by
# app_conf.read_app_credentials):
RABBIT_ROLES = ("crawler", "scrapper", "ragger", "monitor")
# The liveness-check period of the BLOCKING (push-consumer) receive
# (env-overridable, seconds): the wait for the next delivered message is
# gated in chunks of this size, and each expired chunk re-checks the local
# channel / connection objects - a dead channel (broker restart, network
# blip) triggers the reconnect (connect_robust re-establishes the
# connection in the background; connect() re-opens the channel on it) and
# the consumer re-registration, then the wait continues. A chunk timeout
# NEVER ends the receive on its own (wait_timeout=None): it only bounds
# how long a dead channel can hide before being detected. The actual
# wake-up is the broker's PUSH of the next delivery - instant, no polling
# of the queue depth.
IDLE_CHECK_S = float(os.environ.get("RABBIT_IDLE_CHECK_S", "30"))


class RabbitMQClient:
    """
    Unified RabbitMQ client that always connects to a real RabbitMQ server.
    ALL reads use an enforced manual (deferred) acknowledgment: every
    message received with receive_json() - pulled by the PULL path or
    DELIVERED by the push consumer of the BLOCKING path - stays
    unacknowledged at the broker until the worker settles it with
    ack_pending()/requeue_pending(), so a worker crash requeues the
    in-flight message instead of losing it.
    The read has two modes (both with the same deferred-ack discipline):
      * PULL (blocking=False, the default): a non-blocking basic.get - it
        returns right away, with (0, None) when the queue is empty;
      * BLOCKING push consumer (blocking=True, production mode only -
        readonly ignores it): the broker's basic.consume DELIVERS (pushes)
        the next message the moment it arrives, so the receive HANGS on
        the read queue and is woken by the push (no polling).
        wait_timeout bounds the idle wait: wait_timeout=None (the
        permanent agents) never ends on an idle timeout; wait_timeout=X
        (the monitor) returns (0, None) after X seconds of idle so the
        caller can run its periodic tick (the chart re-render) and
        re-wait. The wait is transparently resilient: a dead channel
        triggers the reconnect + the consumer re-registration and the
        wait continues.
    In production mode ack_pending() consumes the message (removes it from
    the queue) and requeue_pending() puts it back for reprocessing; in
    readonly mode BOTH settle calls are non-destructive - the message is
    put back onto the head of the queue (the queue is never drained, so
    runs can be repeated) - and writes go to an internal buffer so the
    server remains unchanged. Every settle is wrapped in its own AMQP
    transaction (tx.commit on exit - a no-op re-entry on a non-transactional
    channel): transaction mode is sticky per channel (see the module
    docstring), so the commit is what makes a plain settle take effect on
    a channel that a previous publish_and_ack_json() left transactional.
    publish_and_ack_json() goes one step
    further: it publishes the result and acknowledges the in-flight input
    message inside a single AMQP transaction, so the two effects commit
    atomically (a pre-commit failure/crash rolls both back and the input
    is requeued - no duplicate publish for one input message).
    Attributes:
        PREFETCH_COUNT: basic.qos limit - exactly one unacknowledged
                        message per worker (channel) at a time.
        _connected: Whether the client is connected.
        _pending_message: The in-flight message (pulled or delivered),
                          None when no message is in flight.
        _msg_q: The asyncio bridge of the blocking (push-consumer)
                receive: the delivery callback pushes the in-flight
                message onto it and the waiting receive_json(blocking=True)
                wakes on the put (instant push wake-up - no polling).
        _consumer_tag / _consumer_channel / _consumer_queue /
        _consumer_queue_name: the basic.consume registration of the
                client's read queue (None when no consumer is registered);
                the consumer dies with its channel and is re-registered by
                _ensure_consumer() after any channel (re)open.
        _messages: Dictionary mapping queue names to buffered messages (readonly writes).
        _publish_count: Counter for number of buffered messages (readonly writes).
    Example:
        # Production
        async with RabbitMQClient(readonly=False) as client:
            await client.connect()
            await client.publish_json({"data": "message"})
        # Readonly mode
        async with RabbitMQClient(readonly=True) as client:
            await client.connect()
            await client.publish_json({"data": "message"})
    """
    # Exactly one unacknowledged message per worker at a time (basic.qos):
    # a busy worker holds its single in-flight message until it is settled,
    # so the broker hands the next message to another idle worker of the
    # same consumer group. The AMQP heartbeat of the broker connection is
    # configured at the broker/docker level (the client no longer tunes
    # it): the broker closes the connection only after 2x the negotiated
    # value of total frame silence, so the window matters only when the
    # worker is truly frozen (wedged process, network partition): then the
    # broker requeues the in-flight message and the channel is re-opened on
    # the next pull (see receive_json()).
    PREFETCH_COUNT = 1
    def __init__(
        self,
        host: str = "localhost",
        port: int = 5672,
        vhost: str = "/",
        publish_queue_name: Optional[str] = None,
        receive_queue_name: Optional[str] = None,
        username: str = "guest",
        password: str = "guest",
        readonly: Optional[bool] = None
    ) -> None:
        """
        Initialize the RabbitMQ client.
        Args:
            host: RabbitMQ server hostname.
            port: RabbitMQ server port.
            vhost: Virtual host to connect to.
            publish_queue_name: Default queue name for publishing.
            receive_queue_name: Default queue name for receiving.
            username: RabbitMQ username.
            password: RabbitMQ password.
            readonly: If True, enables readonly mode (real connection,
                      non-destructive reads, buffered writes). If False, uses
                      full real RabbitMQ semantics. If None, checks the DEBUG
                      environment variable.
        """
        # Determine if we should use readonly mode
        if readonly is None:
            import os
            readonly = os.environ.get('DEBUG', '').lower() in ('true', '1', 'yes')
        self.readonly = readonly
        self._host = host
        self._port = port
        self._vhost = vhost
        self._publish_queue_name = publish_queue_name
        self._receive_queue_name = receive_queue_name
        self._username = username
        self._password = password
        self._connection = None
        self._channel = None
        # Readonly-mode attributes (write buffer + connection flag)
        self._connected = False
        self._messages: Dict[str, deque] = {}
        self._publish_count = 0
        # Enforced deferred-ack (manual acknowledgment) state: the message
        # received with receive_json() that is being processed right now;
        # None when no message is in flight.
        self._pending_message = None
        # Push-consumer (blocking receive) state: the broker's basic.consume
        # delivery callback pushes the delivered messages onto _msg_q (the
        # asyncio bridge), and the waiting receive_json(blocking=True) wakes
        # on the put (instant push wake-up - no polling of the queue).
        # Exactly ONE consumer per channel / read queue; it is
        # (re)established by _ensure_consumer() after every channel
        # (re)open (a consumer dies with its channel).
        self._msg_q: Optional["asyncio.Queue"] = None
        self._consumer_tag: Optional[str] = None
        self._consumer_channel = None
        self._consumer_queue = None
        self._consumer_queue_name: Optional[str] = None

    @property
    def host(self) -> str:
        return self._host

    @host.setter
    def host(self, value: str) -> None:
        if self._connection is not None:
            raise RuntimeError("Cannot change host while connected. Close connection first.")
        self._host = value

    @property
    def port(self) -> int:
        return self._port

    @port.setter
    def port(self, value: int) -> None:
        if self._connection is not None:
            raise RuntimeError("Cannot change port while connected. Close connection first.")
        self._port = value

    @property
    def publish_queue_name(self) -> Optional[str]:
        return self._publish_queue_name

    @publish_queue_name.setter
    def publish_queue_name(self, value: Optional[str]) -> None:
        self._publish_queue_name = value

    @property
    def receive_queue_name(self) -> Optional[str]:
        return self._receive_queue_name

    @receive_queue_name.setter
    def receive_queue_name(self, value: Optional[str]) -> None:
        self._receive_queue_name = value

    @property
    def connected(self) -> bool:
        """Whether the client is connected (the public face of _connected:
        the monitor's healthz / the agents' MonitorLogger guard)."""
        return self._connected

    async def connect(self) -> int:
        """
        Connect to the real RabbitMQ server.
        In readonly mode the same real connection is used, but reads become
        non-destructive (the in-flight message is put back onto the head of
        the queue when settled) and writes are buffered.
        The AMQP heartbeat is configured at the broker/docker level (the
        client no longer tunes it): the broker closes the connection only
        after 2x the negotiated heartbeat value of total frame silence, so
        the window applies only to a truly frozen worker (its in-flight
        message is requeued by the broker and the channel is re-opened on
        the next pull). The channel is limited to
        exactly PREFETCH_COUNT unacknowledged message(s), and messages are
        acknowledged only after their processing completes (see
        receive_json(), ack_pending() and requeue_pending()), so a worker
        crash leaves the message unacknowledged and the broker requeues it
        instead of losing it. The channel is opened as part of the connect
        routine: if the connection is already alive but the channel was
        closed by the broker or a network failure, connect() re-opens the
        channel on the existing connection (re-applying the prefetch limit)
        instead of failing - it is the single place where the channel is
        (re)established.
        Returns:
            0 on success, -1 on failure (or the client is already connected
            with a live channel).
        """
        if self._channel is not None and not self._channel.is_closed:
            logger.error("RabbitMQ ERROR. Client is already opened!")
            return -1
        # The channel is missing/closed: prefer re-opening it on the existing
        # (robust) connection and re-applying the prefetch limit; if that
        # fails (e.g. the connection itself is gone or is in the middle of a
        # reconnection), drop the old connection and fall back to a fresh
        # connect_robust below.
        if self._connection is not None:
            try :
                # publisher_confirms=False: the channel must stay switchable
                # to AMQP transaction (tx) mode for the atomic
                # publish_and_ack_json() settle - a channel opened in
                # confirm mode cannot be switched to tx mode (and the
                # transaction's commit-ok already guarantees the buffered
                # publishes reached the broker).
                self._channel = await self._connection.channel(publisher_confirms=False)
                await self._channel.set_qos(prefetch_count=self.PREFETCH_COUNT)
            except Exception as e:
                logger.warning(f"RabbitMQ: could not re-open the channel on the existing connection ({e}); "
                               "falling back to a fresh connection")
                try :
                    if not self._connection.is_closed :
                        await self._connection.close()
                except Exception :
                    pass
                self._connection = None
                self._channel = None
            else :
                self._connected = True
                logger.info(f"RabbitMQ channel re-opened on the existing connection to {self._host}:{self._port} "
                            f"(prefetch={self.PREFETCH_COUNT})")
                return 0
        try:
            # connect_robust automatically handles reconnects
            self._connection = await aio_pika.connect_robust(
                host=self._host,
                port=self._port,
                virtualhost=self._vhost,
                login=self._username,
                password=self._password,
            )
            # Open the worker channel and limit it to exactly
            # PREFETCH_COUNT unacknowledged messages (basic.qos). With many
            # workers of the same consumer group this guarantees that each
            # worker holds at most one message in flight; the next message
            # is delivered only to a worker whose previous message has
            # already been acknowledged or rejected.
            # publisher_confirms=False: the channel must stay switchable to
            # AMQP transaction (tx) mode for the atomic
            # publish_and_ack_json() settle - a channel opened in confirm
            # mode cannot be switched to tx mode (and the transaction's
            # commit-ok already guarantees the buffered publishes reached
            # the broker).
            self._channel = await self._connection.channel(publisher_confirms=False)
            await self._channel.set_qos(prefetch_count=self.PREFETCH_COUNT)
            self._connected = True
            if self.readonly:
                logger.info(f"RabbitMQ connected to {self._host}:{self._port} (readonly: non-destructive reads, buffered writes)")
            else:
                logger.info(f"RabbitMQ connected to {self._host}:{self._port} "
                            f"(manual ack, prefetch={self.PREFETCH_COUNT})")
            return 0
        except Exception as e:
            logger.error(f"RabbitMQ ERROR. Failed to connect, error: {e}")
            try :
                if self._connection is not None and not self._connection.is_closed :
                    await self._connection.close()
            except Exception :
                pass
            self._connection = None
            self._channel = None
            self._connected = False
            return -1

    async def disconnect(self) -> None:
        """
        Gracefully disconnect and clean up all resources.
        This method reverses the connection process by closing the connection
        in the correct order and clearing internal state (including the
        readonly write buffer, the in-flight message state and the push
        consumer registration).
        """
        await self._cancel_consumer()
        if self._pending_message is not None :
            logger.info("RabbitMQ: a message is in flight; it is left unacknowledged "
                        "and will be requeued by the broker on channel close.")
            self._pending_message = None
        if self._channel is not None and not self._channel.is_closed :
            await self._channel.close()
            self._channel = None
        if self._connection is not None and not self._connection.is_closed :
            await self._connection.close()
            self._connection = None
        self._connected = False
        if self.readonly :
            self._messages = {}
            logger.info("RabbitMQ connection closed (readonly).")
        else             :
            logger.info("RabbitMQ connection closed.")

    async def restart(self) -> int:
        """
        Restart the RabbitMQ connection by disconnecting and reconnecting.
        This is useful for recovering from errors or when wanting to refresh
        the connection.
        Returns:
            int: Error code from connect() method.
        """
        await self.disconnect()
        return await self.connect()

    async def close(self) -> None:
        """
        Close the RabbitMQ connection (alias for disconnect).
        This method is kept for backward compatibility.
        """
        await self.disconnect()

    async def publish_json(self, data: dict, queue_name: Optional[str] = None) -> int:
        """
        Publish a JSON message.
        In readonly mode the message is buffered internally (the real server
        is not modified); in production mode it is published to the broker.
        Args:
            data: The JSON data to publish.
            queue_name: The queue name to publish to.
        Returns:
            1 on success, 0 on failure.
        """
        if self.readonly:
            return await self._publish_json_buffered(data, queue_name)
        else:
            return await self._publish_json_real(data, queue_name)

    async def _publish_json_real(self, data: dict, queue_name: Optional[str] = None) -> int:
        """Real RabbitMQ implementation of publish_json."""
        if self._channel is None or self._channel.is_closed:
            logger.error("RabbitMQ ERROR. Client is not connected!")
            return 0
        try:
            message_bytes = json.dumps(data).encode("utf-8")
            if queue_name is None:
                queue_name = self._publish_queue_name
            assert queue_name is not None, "RabbitMQ ERROR. Publishing into unspecified queue!"
            await self._channel.default_exchange.publish(
                aio_pika.Message(body=message_bytes, delivery_mode=aio_pika.DeliveryMode.PERSISTENT, content_type="application/json"),
                routing_key=queue_name)
            return 1
        except Exception as e:
            logger.error(f"RabbitMQ ERROR. Failed to publish a message {e}")
            return 0

    async def _publish_json_buffered(self, data: dict, queue_name: Optional[str] = None) -> int:
        """Readonly implementation of publish_json (buffered internally, the server is not modified)."""
        if not self._connected:
            logger.error("RabbitMQ ERROR. Client is not connected!")
            return 0
        try:
            if queue_name is None:
                queue_name = self._publish_queue_name
            assert queue_name is not None, "RabbitMQ ERROR. Publishing into unspecified queue!"
            if queue_name not in self._messages:
                self._messages[queue_name] = deque()
            self._messages[queue_name].append(data)
            self._publish_count += 1
            logger.debug(f"Readonly RabbitMQ buffered message to queue '{queue_name}': {data}")
            return 1
        except Exception as e:
            logger.error(f"RabbitMQ ERROR. Failed to publish a message {e}")
            return 0

    async def receive_json(self, queue_name: Optional[str] = None,
                           blocking: bool = False,
                           wait_timeout: Optional[float] = None) -> Tuple[int, Optional[dict]]:
        """
        Receive a JSON message, one at a time.
        The acknowledgment is ALWAYS deferred (enforced - there is no
        automatic-ack option): the message is pulled (or delivered by the
        push consumer) WITHOUT being acknowledged and stays unacknowledged
        at the broker (held by this worker under the prefetch=1 limit)
        until the worker settles it with ack_pending() or requeue_pending()
        once the processing of its payload is done. If a worker crashes
        before settling the message, the broker requeues it for another
        worker instead of losing it.
        In production mode ack_pending() consumes the message (removes it
        from the queue) and requeue_pending() puts it back for reprocessing.
        In readonly mode BOTH settle calls are non-destructive: the message
        is put back onto the head of the queue, so the queue is never
        drained and the run can be repeated.
        The read mode:
          * blocking=False (the default, the PULL path): a non-blocking
            basic.get - it returns right away;
          * blocking=True (the BLOCKING push-consumer path, production
            mode only - readonly ignores it and stays on the pull path):
            the broker's basic.consume pushes the next delivery the moment
            it arrives - the receive HANGS on the read queue, woken by the
            push (no polling of the queue), and wait_timeout bounds the
            idle wait:
              - wait_timeout=None: the receive never ends on an idle
                timeout (the permanent agents hang on the read forever -
                the run ends only when it is stopped);
              - wait_timeout=X: the receive returns (0, None) after X
                seconds of idle (the caller's periodic tick - the monitor's
                chart re-render - runs, and it re-waits).
        Args:
            queue_name: The queue name to receive from.
            blocking: Use the BLOCKING push-consumer read path (production
                      mode only; readonly stays on the pull path).
            wait_timeout: The maximal idle wait in seconds (blocking mode
                          only; None = hang indefinitely).
        Returns:
            Tuple of (status_code, message):
            - (1, message) if message was received (it is now in flight and
              must be settled with ack_pending()/requeue_pending())
            - (0, None) if the queue is empty (pull mode) or the idle wait
              timed out (blocking mode with wait_timeout)
            - (-1, None) on error (or a message is already in flight and
              not settled yet; a JSON-undecodable poison message is
              acked+dropped by the driver itself in both modes)
        """
        if self.readonly:
            return await self._receive_json_readonly(queue_name)
        if blocking :
            if queue_name is None :
                queue_name = self._receive_queue_name
            assert queue_name is not None, "RabbitMQ ERROR. Receiving from unspecified queue!"
            return await self._receive_json_consume(queue_name, wait_timeout)
        return await self._receive_json_real(queue_name)

    async def ack_pending(self) -> int:
        """
        Manually acknowledge the in-flight message (pulled with receive_json()
        - every read is deferred): this marks the processing of the message
        as fully completed and removes it from the queue (production mode).
        Call this only AFTER the processing of the message payload is done
        (e.g. the story has been published to the processed-stories queue, or
        the outcome was decided to be unprocessable). If a worker crashes
        before this call, the message stays unacknowledged and the broker
        requeues it for another worker instead of losing it.
        In readonly mode this is a non-destructive "consumption": the message
        is put back onto the head of the queue (reject with requeue), so the
        queue is never drained.
        The settle is wrapped in its own AMQP transaction (tx.commit on
        exit): the channel may already be in (sticky) transaction mode from
        a previous publish_and_ack_json() - a bare basic.ack / basic.reject
        sent there would be buffered in an open, never-committed
        transaction and never take effect (the message would stay
        unacknowledged, holding the channel's single prefetch slot and
        starving the push consumer). On a non-transactional channel the
        wrap is a transparent no-op re-entry, and the commit also flushes
        anything else buffered on the channel (e.g. a monitor event
        published moments before the settle).
        Returns:
            1 on success, 0 on failure (no message in flight, or the
            acknowledgment could not be sent - the broker then requeues the
            message when the dead connection is detected).
        """
        if self._pending_message is None:
            logger.error("RabbitMQ ERROR. No message in flight to acknowledge!")
            return 0
        message, self._pending_message = self._pending_message, None
        try:
            # The settle is wrapped in its own transaction (tx.commit on
            # exit): the channel may already be in (sticky) AMQP
            # transaction mode from a previous publish_and_ack_json() and a
            # bare settle sent there would be buffered in an open,
            # never-committed transaction - never taking effect (the
            # message would stay unacknowledged, holding the channel's
            # single prefetch slot and starving the push consumer). On a
            # non-transactional channel tx.select is a transparent
            # no-op re-entry.
            if self.readonly:
                # Non-destructive read: put the message back onto the head
                settle = message.reject(requeue=True)
            else:
                settle = message.ack()
            async with Transaction(self._channel):
                await settle
            return 1
        except Exception as e:
            logger.error(f"RabbitMQ ERROR. Failed to acknowledge the in-flight message: {e}")
            # The message is unacknowledged at the broker: if the channel
            # died, the broker requeues it there; re-open the channel for
            # the next pull.
            if self._channel is not None and self._channel.is_closed:
                await self.connect()
            return 0

    async def requeue_pending(self) -> int:
        """
        Reject and requeue the in-flight message (pulled with receive_json()
        - every read is deferred): the message is put back to the head of
        the queue and can be processed again (by this or another worker).

        Use it when the processing of the message payload did not complete
        durably (e.g. publishing the result failed), so the work is not
        lost. In readonly mode this behaves the same as ack_pending(): the
        non-destructive put-back of the head message.
        The requeue is wrapped in its own AMQP transaction (tx.commit on
        exit): the channel may already be in (sticky) transaction mode from
        a previous publish_and_ack_json() - a bare basic.reject sent there
        would be buffered in an open, never-committed transaction and never
        take effect (the message would stay unacknowledged, holding the
        channel's single prefetch slot and starving the push consumer). On
        a non-transactional channel the wrap is a transparent no-op
        re-entry.

        Returns:
            1 on success, 0 on failure (no message in flight, or the reject
            could not be sent - the broker then requeues the message when
            the dead connection is detected).
        """
        if self._pending_message is None:
            logger.error("RabbitMQ ERROR. No message in flight to requeue!")
            return 0
        message, self._pending_message = self._pending_message, None
        try:
            # The settle is wrapped in its own transaction (tx.commit on
            # exit) - see the docstring: on a channel that a previous
            # publish_and_ack_json() left transactional, a bare
            # basic.reject would be buffered in an open, never-committed
            # transaction and never take effect.
            async with Transaction(self._channel):
                await message.reject(requeue=True)
            return 1
        except Exception as e:
            logger.error(f"RabbitMQ ERROR. Failed to requeue the in-flight message: {e}")
            if self._channel is not None and self._channel.is_closed:
                await self.connect()
            return 0

    async def iter_queue_json(self, queue_name: Optional[str] = None, max_messages: int = -1,
                              block: bool = False, wait_timeout: Optional[float] = None) -> AsyncIterator[dict]:
        """
        Receive JSON messages from the queue as an async iterator, one at a
        time.
        Every read uses the same ENFORCED deferred (manual) acknowledgment as
        receive_json(): each message is pulled (or delivered by the push
        consumer) WITHOUT being acknowledged and stays unacknowledged at the
        broker (held by this worker under the prefetch=1 limit) until the
        caller settles it with ack_pending() or requeue_pending() once the
        processing of its payload is done. If a worker crashes before
        settling the message, the broker requeues it for another worker
        instead of losing it.
        The read mode:
          * block=False (the default, the PULL path): the iterator stops
            (returns) when:
            - the queue is exhausted (or the connection is down),
            - max_messages >= 0 and max_messages messages have been yielded
              - checked BEFORE the next pull, so a clean stop never pulls an
              extra message and leaves nothing in flight (max_messages=-1 =
              unlimited), or
            - (readonly) the queue cycled back to an already-seen message:
              the readonly run re-reads the (requeued) head message on every
              iteration, so the head's file_path is remembered per run and,
              as soon as it is observed twice, the in-flight head message is
              settled first (a non-destructive requeue in readonly mode) and
              the iterator stops instead of looping forever on the same file.
          * block=True (the BLOCKING push-consumer path, production mode
            only - readonly stays on the pull path): the queue exhaustion
            NEVER stops the iterator - the read HANGS on the queue and the
            broker pushes the next delivery the moment it arrives (no
            polling). The iterator ends only when max_messages >= 0 and the
            budget is spent (nothing left in flight at the stop) or the
            caller stops the run (SIGINT / crash - the broker requeues the
            in-flight message). A JSON-undecodable poison message is
            acked+dropped by the driver itself and the iterator CONTINUES.
            wait_timeout is passed through to the receive (the monitor uses
            receive_json directly; here it bounds the idle wait per
            iteration).
        Args:
            queue_name: The queue name to receive from.
            max_messages: The maximal number of messages to yield (-1 for
              no limit).
            block: Use the BLOCKING push-consumer read path (production
              mode only; readonly stays on the pull path).
            wait_timeout: The maximal idle wait per read in seconds
              (blocking mode only; None = hang indefinitely).
        Yields:
            One JSON message per iteration (it is now in flight and must be
            settled with ack_pending()/requeue_pending()).
        """
        seen_file_paths: set = set()
        messages_yielded = 0
        while True:
            (status, message) = await self.receive_json(queue_name=queue_name,
                                                        blocking=block and not self.readonly,
                                                        wait_timeout=wait_timeout)
            if status != 1 or message is None:
                if block :
                    # The blocking path: 0 = the idle wait timed out
                    # (wait_timeout) and -1 = a poison message (already
                    # settled by the driver) - either way the run continues
                    # (the caller's tick, then re-wait).
                    continue
                return  # the queue is exhausted (or not connected)
            if self.readonly:
                # The readonly run always re-reads the (requeued) head
                # message: if we have seen this file in this run already,
                # the queue cycled back to it - stop instead of looping
                # forever on the same file. Settle the just-pulled head
                # message first (non-destructive requeue in readonly mode)
                # so nothing is left in flight (unacknowledged) when the
                # run stops.
                file_path_key = message.get("file_path")
                if file_path_key in seen_file_paths:
                    await self.ack_pending()
                    return
                seen_file_paths.add(file_path_key)
            yield message
            messages_yielded += 1
            if max_messages >= 0 and messages_yielded >= max_messages:
                return  # the message budget is spent - no next pull, nothing left in flight

    async def publish_and_ack_json(self, data: dict, queue_name: Optional[str] = None) -> int:
        """
        Atomically publish a JSON message and acknowledge the in-flight
        input message (pulled with receive_json()) in a single AMQP
        transaction (tx.select / tx.commit): the publish to the output
        queue and the basic.ack of the input message are buffered at the
        broker and applied as ONE atomic step on commit.
        Consequences:
        - commit -> the output message becomes visible AND the input
          message is consumed atomically: there is no window in which the
          result has been published but the input is not yet settled, so a
          worker crash can never produce a duplicate publish for the same
          input message;
        - any failure (or a worker crash) before commit -> the transaction
          is rolled back: the publish is discarded AND the input message
          stays unacknowledged, so the broker requeues it for reprocessing
          - the work is redone and published exactly once on success.
        In readonly mode there is no real queue to modify: this falls back
        to the existing non-atomic pair - buffered (non-published) write +
        non-destructive settle of the head message.
        Args:
            data: The JSON data to publish.
            queue_name: Output queue name (defaults to the publish queue
                        set at construction).
        Returns:
            1 on success (committed, or buffered in readonly mode), 0 on
            failure. On a failure with a live channel the in-flight message
            is kept unacknowledged (settle it with requeue_pending()); on a
            failure with a dead channel the broker has already requeued the
            in-flight message, the local in-flight state is cleared and the
            channel is re-opened.
        """
        if self._pending_message is None:
            logger.error("RabbitMQ ERROR. No message in flight to settle - nothing to publish+ack!")
            return 0
        if self.readonly:
            # Buffered write + non-destructive settle (the existing pair)
            status = await self._publish_json_buffered(data, queue_name)
            if status == 1:
                await self.ack_pending()
                return 1
            # Nothing was published: the in-flight message is left untouched
            return 0
        message = self._pending_message
        try:
            async with Transaction(self._channel):  # tx.select on entry
                if queue_name is None:
                    queue_name = self._publish_queue_name
                assert queue_name is not None, "RabbitMQ ERROR. Publishing into unspecified queue!"
                await self._channel.default_exchange.publish(
                    aio_pika.Message(body=json.dumps(data).encode("utf-8"),
                                     delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                                     content_type="application/json"),
                    routing_key=queue_name)
                await message.ack()
            # Clean exit of the context manager -> tx.commit: the publish is
            # visible and the input message is consumed, atomically
            self._pending_message = None
            return 1
        except Exception as e:
            # The context manager rolled the transaction back (the rollback
            # itself may fail on an already-closed channel - that is caught
            # here too): the publish is discarded and the input message is
            # still unacknowledged at the broker.
            logger.error(f"RabbitMQ ERROR. Atomic publish+ack failed (transaction rolled back): {e}")
            if self._channel is None or self._channel.is_closed:
                # The channel died: the broker requeues the unacknowledged
                # in-flight message for another worker; clear the local
                # in-flight state and re-open the channel for the next pull.
                self._pending_message = None
                await self.connect()
            return 0

    async def _receive_json_real(self, queue_name: Optional[str] = None) -> Tuple[int, Optional[dict]]:
        """Real RabbitMQ implementation of receive_json (enforced manual acknowledgment)."""
        if self._channel is None or self._channel.is_closed :
            if self._pending_message is not None :
                # The channel that held the in-flight message died (broker
                # heartbeat timeout / network blip): the broker has requeued
                # that message, so clear the local in-flight state (the
                # message now belongs to whoever re-pulls it) and re-open the
                # channel instead of ending the run.
                self._pending_message = None
            if await self.connect() != 0 :
                logger.error("RabbitMQ error. Client is not connected!")
                return (-1, None)
        if self._pending_message is not None :
            # One message in flight at a time (prefetch=1): the previous one
            # must be settled with ack_pending()/requeue_pending() first.
            logger.error("RabbitMQ ERROR. A message is already in flight (pulled without "
                          "acknowledgment) and not settled yet; call ack_pending() or "
                          "requeue_pending() before pulling another one.")
            return (-1, None)
        if queue_name is None :
            queue_name = self._receive_queue_name
        assert queue_name is not None, "RabbitMQ ERROR. Receiving from unspecified queue!"
        # Create queue handle locally (bypasses broker declare and requires ONLY 'Read' permissions)
        queue = aio_pika.Queue(channel=self._channel, name=queue_name, durable=True,
                               exclusive=False, auto_delete=False, arguments=None)
        try :
            # Fetch a single message WITHOUT acknowledging it (no_ack=False):
            # the broker keeps the message (limiting the channel to
            # PREFETCH_COUNT unacked ones) until it is acknowledged or
            # rejected; fails immediately if the queue is empty or missing
            message = await queue.get(fail=True, no_ack=False)
        except aio_pika.exceptions.QueueEmpty :
            return (0, None)
        except (aio_pika.exceptions.ChannelNotFoundEntity, aio_pika.exceptions.AMQPChannelError, Exception) as fetch_err :
            logger.debug(f"RabbitMQ: queue '{queue_name}' fetch failed: {fetch_err}")
            # Re-open channel if RabbitMQ closed it on failure
            if self._channel.is_closed :
                await self.connect()
            return (0, None)
        # The message is in flight (unacknowledged) from here on: the worker
        # must settle it with ack_pending() or requeue_pending() once the
        # processing of its payload completes
        self._pending_message = message
        try :
            payload = json.loads(message.body.decode("utf-8"))
        except json.JSONDecodeError as e :
            logger.error(f"RabbitMQ ERROR. Failed to decode JSON payload: {e}")
            # Drop the poison message: requeueing it would loop forever
            await self.ack_pending()
            return (-1, None)
        return (1, payload)

    async def _receive_json_readonly(self, queue_name: Optional[str] = None) -> Tuple[int, Optional[dict]]:
        """
        Readonly implementation of receive_json (enforced manual acknowledgment).
        Reads one message from the real broker WITHOUT removing it: the
        message is pulled unacknowledged and held in flight; settling it
        (ack_pending()/requeue_pending()) is non-destructive - the message is
        put back onto the head of the queue - so the queue is never drained
        and runs can be repeated.
        """
        if self._channel is None or self._channel.is_closed:
            if self._pending_message is not None :
                # The channel that held the in-flight message died (broker
                # heartbeat timeout / network blip): the broker has requeued
                # that message, so clear the local in-flight state (the
                # message now belongs to whoever re-pulls it) and re-open the
                # channel instead of ending the run.
                self._pending_message = None
            if await self.connect() != 0 :
                logger.error("RabbitMQ error. Client is not connected!")
                return (-1, None)
        if self._pending_message is not None :
            # One message in flight at a time (prefetch=1): the previous one
            # must be settled with ack_pending()/requeue_pending() first.
            logger.error("RabbitMQ ERROR. A message is already in flight (pulled without "
                          "acknowledgment) and not settled yet; call ack_pending() or "
                          "requeue_pending() before pulling another one.")
            return (-1, None)
        if queue_name is None :
            queue_name = self._receive_queue_name
        assert queue_name is not None, "RabbitMQ ERROR. Receiving from unspecified queue!"
        # Instantiate queue locally in Python without sending AMQP Queue.Declare frame
        queue = aio_pika.Queue(channel=self._channel, name=queue_name, durable=True,
                               exclusive=False, auto_delete=False, arguments=None)
        try :
            # Fetch a single message WITHOUT acknowledging it (no_ack=False):
            # it is put back onto the head of the queue when settled
            message = await queue.get(fail=True, no_ack=False)
        except aio_pika.exceptions.QueueEmpty :
            return (0, None)
        except (aio_pika.exceptions.ChannelNotFoundEntity, aio_pika.exceptions.AMQPChannelError) as fetch_err :
            logger.debug(f"Readonly RabbitMQ: queue '{queue_name}' fetch failed: {fetch_err}")
            # Re-open channel if RabbitMQ closed it on failure
            if self._channel.is_closed:
                await self.connect()
            return (0, None)
        except Exception as e :
            logger.error(f"RabbitMQ ERROR. Failed to get message from queue '{queue_name}': {e}")
            if self._channel.is_closed:
                await self.connect()
            return (-1, None)
        # Non-destructive deferred read: the message is held in flight (it is
        # put back onto the head of the queue when settled)
        self._pending_message = message
        try :
            payload = json.loads(message.body.decode("utf-8"))
            logger.debug(f"Readonly RabbitMQ read message from queue '{queue_name}': {payload}")
            return (1, payload)
        except json.JSONDecodeError as e :
            logger.error(f"Readonly RabbitMQ ERROR. Failed to decode JSON payload: {e}")
            # Put the poison message back (non-destructive); the read-only
            # consumer treats it as unprocessable
            await self.requeue_pending()
            return (-1, None)

    # =====================================================================
    # The BLOCKING push-consumer read path (production mode)
    # ---------------------------------------------------------------------
    # The broker's basic.consume DELIVERS (pushes) the next message of the
    # client's read queue the moment it arrives: the delivery callback
    # bridges the message onto the asyncio queue (_msg_q) and the waiting
    # receive_json(blocking=True) wakes on the put INSTANTLY - the wake-up
    # is a broker push, not a poll of the queue depth. The consumer is
    # registered on a locally-instantiated Queue object (NO queue declare:
    # the pipeline's role users have no configure permission on their
    # queues - basic.consume needs only the 'read' permission, exactly the
    # one the pull path already uses) and it is (re)established by
    # _ensure_consumer() after every channel (re)open - a consumer dies
    # with its channel. The deferred-ack discipline is untouched: the
    # delivery arrives UNACKNOWLEDGED (no_ack=False) under the same
    # prefetch=1 limit, and it is settled by the caller with
    # ack_pending() / requeue_pending() exactly like a pulled message.
    # =====================================================================

    async def _consumer_callback(self, message) -> None:
        """
        The basic.consume delivery callback (aio_pika awaits it): the
        broker pushes the delivered (still UNACKNOWLEDGED - no_ack=False)
        message here the moment it arrives; the callback only bridges it
        onto the asyncio queue the blocking receive waits on, so the
        waiting receive_json(blocking=True) wakes instantly. The
        deferred-ack discipline is untouched: the message becomes the
        in-flight message and is settled by the caller with
        ack_pending() / requeue_pending().
        A delivery that races the consumer teardown (disconnect() / the
        re-registration of _ensure_consumer() clear _msg_q first) is
        rejected with requeue - it is still UNACKNOWLEDGED at the broker,
        so the requeue returns it to the head of the queue (a lost
        wakeup would strand the message unacknowledged until the channel
        dies and the broker requeues it anyway; the requeue settles it at
        once). When the delivery belongs to the CURRENT channel (which may
        be in sticky transaction mode from a previous publish_and_ack_json())
        the reject is committed in its own transaction - a bare reject sent
        there would be buffered in an open, never-committed transaction and
        the message would stay unacknowledged (holding the prefetch slot);
        a delivery of a (re)placed channel is best-effort - the broker
        requeues it when that channel closes.
        """
        if self._msg_q is None:
            try :
                # Settle the racing delivery (see the docstring): the reject
                # goes out on the DELIVERY's channel (delivery tags are
                # per-channel), so the commit must be on that same channel -
                # commit in tx only when the delivery belongs to the
                # current channel object.
                settle_in_tx = False
                if self._channel is not None and not self._channel.is_closed :
                    try :
                        settle_in_tx = (await self._channel.get_underlay_channel()) is message.channel
                    except Exception :
                        settle_in_tx = False
                if settle_in_tx :
                    async with Transaction(self._channel):
                        await message.reject(requeue=True)
                else :
                    await message.reject(requeue=True)
            except Exception :
                # The channel is already closing: the broker requeues the
                # unacknowledged message itself.
                pass
            return
        await self._msg_q.put(message)

    async def _cancel_consumer(self) -> None:
        """
        Drop the registered push consumer (best-effort): called on
        disconnect() and before a re-registration on another channel. A
        channel that is already closed has already forgotten its consumers
        at the broker (they die with the channel), so only a live channel
        needs the basic.cancel frame.
        """
        tag, channel, queue = self._consumer_tag, self._consumer_channel, self._consumer_queue
        self._consumer_tag = None
        self._consumer_channel = None
        self._consumer_queue = None
        self._consumer_queue_name = None
        self._msg_q = None
        if tag is None:
            return
        if queue is not None and channel is not None and not channel.is_closed :
            try :
                await queue.cancel(tag)
            except Exception :
                logger.debug("RabbitMQ: consumer cancel failed (the channel is probably already closed)")

    async def _ensure_consumer(self, queue_name: str) -> int:
        """
        (Re)establish the push consumer for `queue_name` on the CURRENT
        channel (basic.consume, no_ack=False) and return 0 on success /
        -1 when the channel could not be (re)established. It is a no-op
        when a live consumer for this channel + queue is already
        registered; after any channel (re)open (broker restart, network
        blip) the consumer died with the old channel and a fresh one is
        registered here.
        """
        if ( self._consumer_tag is not None
             and self._consumer_channel is not None and self._consumer_channel is self._channel
             and self._consumer_queue_name == queue_name
             and not self._channel.is_closed ) :
            return 0  # a live consumer for this channel + queue - reuse it
        # (Re)establish the channel (connect() re-opens it on the existing
        # robust connection when only the channel died; a fresh connection
        # otherwise).
        if self._channel is None or self._channel.is_closed :
            if self._pending_message is not None :
                # The channel that held the in-flight message died (broker
                # heartbeat timeout / network blip): the broker has
                # requeued that message - clear the local in-flight state
                # (the message now belongs to whoever re-pulls it).
                self._pending_message = None
            if await self.connect() != 0 :
                return -1
        # Drop a stale consumer registered on a dead / foreign channel
        # (best-effort - a dead channel has already forgotten it).
        await self._cancel_consumer()
        # A fresh asyncio bridge + the basic.consume registration on the
        # current channel.
        self._msg_q = asyncio.Queue()
        queue = aio_pika.Queue(channel=self._channel, name=queue_name, durable=True,
                               exclusive=False, auto_delete=False, arguments=None)
        try :
            tag = await queue.consume(self._consumer_callback, no_ack=False)
        except Exception as e :
            logger.error(f"RabbitMQ ERROR. Failed to register the push consumer on '{queue_name}': {e}")
            self._msg_q = None
            return -1
        self._consumer_tag = tag
        self._consumer_channel = self._channel
        self._consumer_queue = queue
        self._consumer_queue_name = queue_name
        logger.info(f"RabbitMQ push consumer registered on '{queue_name}' "
                    f"(tag={tag}, prefetch={self.PREFETCH_COUNT}, no_ack=False)")
        return 0

    async def _receive_json_consume(self, queue_name: str, wait_timeout: Optional[float]) -> Tuple[int, Optional[dict]]:
        """
        Push-consumer implementation of receive_json (production mode,
        blocking): the broker DELIVERS (pushes) the next message of the
        queue the moment it arrives (the registered consumer wakes the
        waiting receive instantly - no polling of the queue), and the
        message is handled with the SAME enforced deferred-ack discipline
        as the pull path (in flight, settled with ack_pending() /
        requeue_pending()). The receive hangs on the read until:
          * a message is delivered -> (1, payload);
          * (wait_timeout given) wait_timeout seconds pass without a
            delivery -> (0, None) - the caller (the monitor) runs its
            periodic tick and calls again; with wait_timeout=None the
            receive NEVER returns on an idle timeout (the permanent agents
            hang on the read indefinitely);
          * a JSON-undecodable (poison) message -> acked+dropped here,
            (-1, None).
        The wait is transparently resilient: it is gated in IDLE_CHECK_S
        chunks, and each expired chunk re-checks the local channel /
        connection objects at the top of the loop - a dead channel
        (broker restart, network blip) triggers the reconnect
        (connect_robust re-establishes the connection in the background;
        connect() re-opens the channel) and the consumer re-registration,
        then the wait continues. A broker that cannot be reached yet is
        simply retried on the same gate (the permanent consumer outlives
        broker outages), and the wait_timeout deadline is honored even
        while the broker is down.
        """
        loop = asyncio.get_running_loop()
        deadline = None if wait_timeout is None else loop.time() + wait_timeout
        while True :
            # The deadline of the bounded wait (the caller's periodic
            # tick): honored even while the broker is unreachable.
            if deadline is not None and loop.time() >= deadline :
                return (0, None)
            # (Re)establish the channel / connection (the same discipline
            # as the pull path: connect() re-opens the channel on the
            # existing robust connection when only the channel died).
            if self._channel is None or self._channel.is_closed \
                    or (self._connection is not None and self._connection.is_closed) :
                if self._pending_message is not None :
                    # The channel that held the in-flight message died:
                    # the broker has requeued it - clear the local
                    # in-flight state.
                    self._pending_message = None
                if await self.connect() != 0 :
                    logger.warning(f"RabbitMQ: the broker at {self._host}:{self._port} is not reachable; "
                                   f"the blocking receive retries within {IDLE_CHECK_S:g}s")
                    await asyncio.sleep(IDLE_CHECK_S)
                    continue
            if await self._ensure_consumer(queue_name) != 0 :
                await asyncio.sleep(IDLE_CHECK_S)
                continue
            # Wait for the next PUSHED delivery: the chunk timeout is the
            # liveness gate (it re-checks the channel health at the top of
            # the loop); with wait_timeout=None the chunks never return
            # control to the caller - the receive hangs on the read until
            # a message arrives.
            chunk = IDLE_CHECK_S if deadline is None else min(IDLE_CHECK_S, deadline - loop.time())
            if chunk <= 0 :
                return (0, None)  # the wait_timeout deadline passed with no delivery
            try :
                message = await asyncio.wait_for(self._msg_q.get(), timeout=chunk)
            except asyncio.TimeoutError :
                continue  # the liveness gate expired - re-check the channel, keep waiting
            # The delivery is in flight (unacknowledged) from here on: the
            # caller must settle it with ack_pending() / requeue_pending().
            self._pending_message = message
            try :
                payload = json.loads(message.body.decode("utf-8"))
            except json.JSONDecodeError as e :
                logger.error(f"RabbitMQ ERROR. Failed to decode JSON payload: {e}")
                # Drop the poison message: requeueing it would loop forever.
                await self.ack_pending()
                return (-1, None)
            return (1, payload)

    # Readonly-buffer helpers (for testing purposes)
    async def get_queue_size(self, queue_name: Optional[str] = None) -> int:
        """Get the number of messages in a queue (for testing purposes)."""
        if queue_name is None:
            queue_name = self._publish_queue_name
        if queue_name is None or queue_name not in self._messages:
            return 0
        return len(self._messages[queue_name])

    async def clear_queue(self, queue_name: Optional[str] = None) -> None:
        """Clear all buffered messages from a queue (for testing purposes)."""
        if queue_name is None:
            queue_name = self._publish_queue_name
        if queue_name is not None and queue_name in self._messages:
            self._messages[queue_name].clear()
            logger.debug(f"Readonly RabbitMQ cleared buffer of queue '{queue_name}'")

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.disconnect()
