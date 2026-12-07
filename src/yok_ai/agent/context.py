"""Provider-independent Conversation Context Manager for YOK AI.

Maintains structured, in-memory conversation history across multi-turn chat
and agentic ReAct workflows. Enforces message sequence invariants, ReAct tool
call resolution, defensive immutability, output truncation, and sliding-window
history budgeting.
"""

import copy
from typing import Any, Dict, List, Optional, Set
import uuid

from pydantic import ValidationError

from yok_ai.exceptions import ContextError
from yok_ai.llm.types import (
    GenerationRequest,
    Message,
    Role,
    ToolCall,
    ToolDefinition,
)


class ConversationContext:
    """Manages multi-turn conversation state, system instructions, and tool tracking.

    Intended strictly for synchronous sequential execution and is not thread-safe
    for concurrent access. Maintains strict trajectory rules, prevents message
    mutation via defensive copies, and validates all inbound messages through
    existing Pydantic models.
    """

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        session_id: Optional[str] = None,
        max_messages: Optional[int] = None,
        max_tool_output_chars: int = 8000,
    ) -> None:
        """Initialize a new conversation context.

        Args:
            system_prompt: Optional system instructions pinned to index 0.
            session_id: Optional unique session identifier. Auto-generated if None.
            max_messages: Optional maximum message history budget for pruning.
            max_tool_output_chars: Maximum character limit for tool execution outputs.

        Raises:
            ContextError: If arguments fail type, value, or boundary validation.
        """
        # Validate session_id
        if session_id is not None:
            if not isinstance(session_id, str) or not session_id.strip():
                raise ContextError("session_id must be a non-empty string")
            self._session_id = session_id.strip()
        else:
            self._session_id = str(uuid.uuid4())

        # Validate max_messages
        if max_messages is not None:
            if isinstance(max_messages, bool) or not isinstance(max_messages, int) or max_messages <= 0:
                raise ContextError("max_messages must be a positive integer")
            self._max_messages = max_messages
        else:
            self._max_messages = None

        # Validate max_tool_output_chars
        if (
            isinstance(max_tool_output_chars, bool)
            or not isinstance(max_tool_output_chars, int)
            or max_tool_output_chars < 50
        ):
            raise ContextError("max_tool_output_chars must be an integer >= 50")
        self._max_tool_output_chars = max_tool_output_chars

        # Internal state
        self._messages: List[Message] = []
        self._pending_tool_calls: List[ToolCall] = []
        self._fulfilled_tool_call_ids: Set[str] = set()

        # Initialize system prompt if provided
        if system_prompt is not None:
            self.set_system_prompt(system_prompt)

    @property
    def session_id(self) -> str:
        """Return the unique identifier for this conversation session."""
        return self._session_id

    @property
    def system_prompt(self) -> Optional[str]:
        """Return the active system prompt content, or None if unset."""
        if self._messages and self._messages[0].role == Role.SYSTEM:
            return self._messages[0].content
        return None

    def set_system_prompt(self, content: str) -> Message:
        """Set or update the canonical system prompt at index 0.

        Args:
            content: System prompt instructions.

        Returns:
            A defensive copy of the newly set system Message.

        Raises:
            ContextError: If content is empty, whitespace-only, or not a string.
        """
        if not isinstance(content, str) or not content.strip():
            raise ContextError("System prompt must be a non-empty string")

        try:
            msg = Message(role=Role.SYSTEM, content=content.strip())
        except ValidationError as err:
            raise ContextError(f"Failed to create system message: {err}", cause=err) from err

        if self._messages and self._messages[0].role == Role.SYSTEM:
            self._messages[0] = msg
        else:
            self._messages.insert(0, msg)

        return copy.deepcopy(msg)

    def add_user_message(self, content: str) -> Message:
        """Validate and append a user message to the conversation history.

        Args:
            content: Text prompt from the user.

        Returns:
            A defensive copy of the appended Message.

        Raises:
            ContextError: If outstanding tool calls are unresolved, or if the
                message sequence transition is invalid.
        """
        if self._pending_tool_calls:
            raise ContextError(
                f"Cannot add user message while {len(self._pending_tool_calls)} tool call(s) remain unresolved"
            )

        if self._messages:
            last_role = self._messages[-1].role
            if last_role == Role.TOOL:
                raise ContextError(
                    "Cannot add user message immediately after tool results; assistant response expected"
                )
            if last_role == Role.USER:
                raise ContextError(
                    "Cannot add user message immediately following another user message; assistant response expected"
                )

        if not isinstance(content, str) or not content.strip():
            raise ContextError("User message content must be a non-empty string")

        try:
            msg = Message(role=Role.USER, content=content)
        except ValidationError as err:
            raise ContextError(f"Invalid user message: {err}", cause=err) from err

        self._messages.append(msg)
        self._prune_history()
        return copy.deepcopy(msg)

    def add_assistant_message(
        self,
        content: Optional[str] = None,
        tool_calls: Optional[List[ToolCall]] = None,
    ) -> Message:
        """Validate and append an assistant turn containing text, tool calls, or both.

        Args:
            content: Optional assistant text response.
            tool_calls: Optional list of structured tool calls emitted by the model.

        Returns:
            A defensive copy of the appended Message.

        Raises:
            ContextError: If outstanding tool calls are unresolved, preceding turn
                is invalid, duplicate non-empty tool IDs exist, or message validation fails.
        """
        if self._pending_tool_calls:
            raise ContextError(
                f"Cannot add assistant message while {len(self._pending_tool_calls)} tool call(s) remain unresolved"
            )

        if not self._messages:
            raise ContextError("Cannot add assistant message without a preceding user message")

        last_role = self._messages[-1].role
        if last_role == Role.SYSTEM:
            raise ContextError(
                "Cannot add assistant message immediately following system prompt; user message expected"
            )
        if last_role == Role.ASSISTANT:
            raise ContextError(
                "Cannot add assistant message immediately following another assistant message"
            )

        try:
            msg = Message(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)
        except ValidationError as err:
            raise ContextError(f"Invalid assistant message: {err}", cause=err) from err

        # Validate tool-call IDs on the validated message tool_calls
        if msg.tool_calls:
            seen_ids: Set[str] = set()
            for tc in msg.tool_calls:
                if tc.id is not None:
                    if not tc.id.strip():
                        raise ContextError("Tool call id cannot be empty or whitespace-only")
                    if tc.id != tc.id.strip():
                        raise ContextError(
                            f"Tool call id '{tc.id}' cannot have leading or trailing whitespace"
                        )
                    if tc.id in seen_ids:
                        raise ContextError(
                            f"Duplicate tool call id '{tc.id}' within assistant message"
                        )
                    seen_ids.add(tc.id)

        self._fulfilled_tool_call_ids.clear()
        if msg.tool_calls:
            self._pending_tool_calls = copy.deepcopy(msg.tool_calls)

        self._messages.append(msg)
        self._prune_history()
        return copy.deepcopy(msg)

    def add_tool_result(
        self,
        tool_name: str,
        content: str,
        tool_call_id: Optional[str] = None,
    ) -> Message:
        """Append a tool execution result, matching against outstanding tool calls.

        Applies length truncation guards when content exceeds max_tool_output_chars.
        Transactional: mutates no internal state until validation and message
        construction have succeeded.

        Args:
            tool_name: Name of the executed tool.
            content: Raw output generated by the tool.
            tool_call_id: Optional identifier matching the initiating ToolCall.

        Returns:
            A defensive copy of the appended Message.

        Raises:
            ContextError: If no tool calls are pending, tool name mismatches,
                tool_call_id is unknown or already fulfilled, matching without ID
                is ambiguous, or arguments are invalid.
        """
        # Step 1: Validate input arguments
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ContextError("tool_name must be a non-empty string")
        if tool_name != tool_name.strip():
            raise ContextError(f"tool_name '{tool_name}' cannot have leading or trailing whitespace")

        if not isinstance(content, str):
            raise ContextError("Tool result content must be a string")

        if tool_call_id is not None:
            if not isinstance(tool_call_id, str) or not tool_call_id.strip():
                raise ContextError("tool_call_id must be a non-empty string if provided")
            if tool_call_id != tool_call_id.strip():
                raise ContextError(
                    f"tool_call_id '{tool_call_id}' cannot have leading or trailing whitespace"
                )

        if not self._pending_tool_calls:
            raise ContextError(f"Unexpected tool result for '{tool_name}': no tool calls are pending")

        # Steps 2 & 3: Find matching pending tool call without modifying internal state & validate consistency
        if tool_call_id is not None:
            if tool_call_id in self._fulfilled_tool_call_ids:
                raise ContextError(f"Duplicate tool result for tool call id '{tool_call_id}'")

            matched_idx: Optional[int] = None
            for idx, tc in enumerate(self._pending_tool_calls):
                if tc.id == tool_call_id:
                    matched_idx = idx
                    break

            if matched_idx is None:
                raise ContextError(
                    f"Unknown tool call id '{tool_call_id}': not found in pending tool calls"
                )

            matched_tc = self._pending_tool_calls[matched_idx]
            if matched_tc.function.name != tool_name:
                raise ContextError(
                    f"Tool name mismatch for tool call id '{tool_call_id}': "
                    f"expected '{matched_tc.function.name}', got '{tool_name}'"
                )
            # Step 4: Determine resolved tool-call ID
            resolved_tool_call_id = tool_call_id
        else:
            matching_indices = [
                idx for idx, tc in enumerate(self._pending_tool_calls)
                if tc.function.name == tool_name
            ]

            if len(matching_indices) == 0:
                pending_names = [tc.function.name for tc in self._pending_tool_calls]
                raise ContextError(
                    f"Tool name mismatch: pending calls expect one of {pending_names}, got '{tool_name}'"
                )
            elif len(matching_indices) > 1:
                raise ContextError(
                    f"Ambiguous tool call match for '{tool_name}': multiple ({len(matching_indices)}) "
                    f"pending tool calls match this function name. An explicit tool_call_id is required."
                )

            matched_idx = matching_indices[0]
            matched_tc = self._pending_tool_calls[matched_idx]
            # Step 4: Determine resolved tool-call ID
            resolved_tool_call_id = matched_tc.id

        # Step 5: Truncate tool output
        truncated_content = self._truncate_tool_output(content)

        # Step 6: Construct and validate the TOOL Message
        try:
            msg = Message(
                role=Role.TOOL,
                content=truncated_content,
                tool_name=tool_name,
                tool_call_id=resolved_tool_call_id,
            )
        except ValidationError as err:
            raise ContextError(f"Invalid tool message: {err}", cause=err) from err

        # Step 7: Mutate state only after all validations and message construction have succeeded
        self._pending_tool_calls.pop(matched_idx)
        if resolved_tool_call_id:
            self._fulfilled_tool_call_ids.add(resolved_tool_call_id)
        self._messages.append(msg)
        self._prune_history()

        # Step 8: Return defensive copy
        return copy.deepcopy(msg)

    def _truncate_tool_output(self, content: str) -> str:
        """Truncate oversized tool output while preserving head, tail, and informative marker.

        Ensures final string length does not exceed max_tool_output_chars.
        """
        orig_len = len(content)
        if orig_len <= self._max_tool_output_chars:
            return content

        marker = f"\n... [output truncated from {orig_len} to {self._max_tool_output_chars} characters] ...\n"
        available = self._max_tool_output_chars - len(marker)

        if available < 0:
            marker = f"... [output truncated: {orig_len}->{self._max_tool_output_chars} chars] ..."
            available = self._max_tool_output_chars - len(marker)
            if available < 0:
                return marker[: self._max_tool_output_chars]

        head_len = available // 2
        tail_len = available - head_len
        head = content[:head_len]
        tail = content[orig_len - tail_len :] if tail_len > 0 else ""

        return f"{head}{marker}{tail}"

    def _prune_history(self) -> None:
        """Prune oldest complete conversation units if history exceeds max_messages.

        Preserves system prompt at index 0, chronological ordering, and never
        prunes an active or incomplete tool execution sequence.
        """
        if self._max_messages is None:
            return

        if len(self._messages) <= self._max_messages:
            return

        has_sys = bool(self._messages and self._messages[0].role == Role.SYSTEM)
        sys_msg = [self._messages[0]] if has_sys else []
        conv_messages = self._messages[1:] if has_sys else self._messages[:]

        # Group non-system messages into discrete conversation units starting at USER
        units: List[List[Message]] = []
        current_unit: List[Message] = []
        for msg in conv_messages:
            if msg.role == Role.USER and current_unit:
                units.append(current_unit)
                current_unit = [msg]
            else:
                current_unit.append(msg)
        if current_unit:
            units.append(current_unit)

        # Prune oldest complete units while budget is exceeded
        while len(self._messages) > self._max_messages and len(units) > 1:
            oldest_unit = units[0]
            # A unit is safely complete if it ends with an ASSISTANT response
            if oldest_unit[-1].role == Role.ASSISTANT:
                units.pop(0)
                rebuilt = sys_msg[:]
                for u in units:
                    rebuilt.extend(u)
                self._messages = rebuilt
            else:
                # Incomplete turn: retain history to maintain conversation integrity
                break

    def get_messages(self) -> List[Message]:
        """Return a defensive deep copy of all messages in history."""
        return copy.deepcopy(self._messages)

    def get_last_message(self) -> Optional[Message]:
        """Return a defensive deep copy of the most recent message, or None if empty."""
        if not self._messages:
            return None
        return copy.deepcopy(self._messages[-1])

    def count_messages(self) -> int:
        """Return the total number of messages in history, including system prompt."""
        return len(self._messages)

    def to_generation_request(
        self,
        tools: Optional[List[ToolDefinition]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
        model: Optional[str] = None,
        response_format: Optional[Any] = None,
        think: Optional[bool] = None,
    ) -> GenerationRequest:
        """Build a standardized GenerationRequest from current conversation history.

        Args:
            tools: Optional tool definitions available to the model.
            temperature: Sampling temperature (0.0 to 2.0).
            max_tokens: Maximum completion tokens to generate (> 0).
            num_ctx: Context window size in tokens (> 0).
            model: Optional per-request model override.
            response_format: Optional structured output specification.
            think: Optional model-specific thinking toggle.

        Returns:
            A validated GenerationRequest payload.

        Raises:
            ContextError: If history is empty or GenerationRequest validation fails.
        """
        if not self._messages:
            raise ContextError("Cannot construct GenerationRequest from empty conversation history")

        try:
            return GenerationRequest(
                messages=copy.deepcopy(self._messages),
                tools=copy.deepcopy(tools) if tools is not None else None,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                num_ctx=num_ctx,
                response_format=response_format,
                think=think,
            )
        except ValidationError as err:
            raise ContextError(f"Failed to construct GenerationRequest: {err}", cause=err) from err

    def to_recovery_generation_request(
        self,
        recovery_guidance: str,
        *,
        tools: Optional[List[ToolDefinition]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
        model: Optional[str] = None,
        response_format: Optional[Any] = None,
        think: Optional[bool] = None,
    ) -> GenerationRequest:
        """Build a GenerationRequest carrying ephemeral corrective guidance without mutating
        committed ConversationContext history or violating strict role-ordering invariants.
        """
        if not isinstance(recovery_guidance, str) or not recovery_guidance.strip():
            raise ContextError("recovery_guidance must be a non-empty string")
        base_req = self.to_generation_request(
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
            model=model,
            response_format=response_format,
            think=think,
        )
        msgs = list(base_req.messages)
        guidance_clean = recovery_guidance.strip()
        if msgs and msgs[-1].role == Role.USER:
            base_text = msgs[-1].content or ""
            msgs[-1] = Message(
                role=Role.USER,
                content=f"{base_text}\n\n{guidance_clean}" if base_text else guidance_clean,
            )
        else:
            msgs.append(Message(role=Role.USER, content=guidance_clean))

        try:
            return GenerationRequest(
                messages=msgs,
                tools=base_req.tools,
                model=base_req.model,
                temperature=base_req.temperature,
                max_tokens=base_req.max_tokens,
                num_ctx=base_req.num_ctx,
                response_format=base_req.response_format,
                think=base_req.think,
            )
        except ValidationError as err:
            raise ContextError(f"Failed to construct recovery GenerationRequest: {err}", cause=err) from err

    def clear(self) -> None:
        """Clear conversation turns (user, assistant, tool) while preserving system prompt."""
        if self._messages and self._messages[0].role == Role.SYSTEM:
            self._messages = [self._messages[0]]
        else:
            self._messages = []
        self._pending_tool_calls.clear()
        self._fulfilled_tool_call_ids.clear()

    def reset(self, new_system_prompt: Optional[str] = None) -> None:
        """Purge all messages and state, optionally setting a new system prompt."""
        self._messages = []
        self._pending_tool_calls.clear()
        self._fulfilled_tool_call_ids.clear()
        if new_system_prompt is not None:
            self.set_system_prompt(new_system_prompt)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize context state to a primitive dictionary for persistence."""
        return {
            "session_id": self._session_id,
            "max_messages": self._max_messages,
            "max_tool_output_chars": self._max_tool_output_chars,
            "messages": [m.model_dump(mode="json") for m in self._messages],
            "pending_tool_calls": [tc.model_dump(mode="json") for tc in self._pending_tool_calls],
            "fulfilled_tool_call_ids": sorted(list(self._fulfilled_tool_call_ids)),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationContext":
        """Reconstruct a ConversationContext from serialized primitive data.

        Validates the entire message trajectory, ReAct tool sequences, pending
        tool consistency, and boundary constraints.

        Args:
            data: Dictionary generated by to_dict().

        Returns:
            A validated ConversationContext instance.

        Raises:
            ContextError: If serialized data is malformed or violates conversation rules.
        """
        if not isinstance(data, dict):
            raise ContextError("Serialized data must be a dictionary")

        try:
            if "session_id" not in data or "messages" not in data:
                raise ContextError(
                    "Serialized data missing required keys: 'session_id' and 'messages'"
                )

            session_id = data["session_id"]
            if not isinstance(session_id, str) or not session_id.strip():
                raise ContextError("Serialized session_id must be a non-empty string")

            max_messages = data.get("max_messages")
            if max_messages is not None:
                if isinstance(max_messages, bool) or not isinstance(max_messages, int) or max_messages <= 0:
                    raise ContextError("Serialized max_messages must be a positive integer or None")

            max_tool_output_chars = data.get("max_tool_output_chars", 8000)
            if (
                isinstance(max_tool_output_chars, bool)
                or not isinstance(max_tool_output_chars, int)
                or max_tool_output_chars < 50
            ):
                raise ContextError("Serialized max_tool_output_chars must be an integer >= 50")

            raw_messages = data["messages"]
            if not isinstance(raw_messages, list):
                raise ContextError("Serialized messages must be a list")

            reconstructed_messages: List[Message] = []
            for idx, raw_m in enumerate(raw_messages):
                if not isinstance(raw_m, dict):
                    raise ContextError(f"Serialized message at index {idx} must be a dictionary")
                try:
                    msg = Message.model_validate(raw_m)
                except ValidationError as err:
                    raise ContextError(
                        f"Malformed message at index {idx} in serialized data: {err}", cause=err
                    ) from err

                reconstructed_messages.append(msg)

            # Invariant check 1: SYSTEM message can only exist at index 0
            for idx, msg in enumerate(reconstructed_messages):
                if msg.role == Role.SYSTEM and idx != 0:
                    raise ContextError(f"System message can only appear at index 0, found at index {idx}")

            # Replay and validate trajectory
            has_sys = bool(reconstructed_messages and reconstructed_messages[0].role == Role.SYSTEM)
            non_sys_messages = reconstructed_messages[1:] if has_sys else reconstructed_messages[:]

            sim_pending_calls: List[ToolCall] = []
            sim_fulfilled_ids: Set[str] = set()

            if non_sys_messages:
                if non_sys_messages[0].role != Role.USER:
                    raise ContextError(
                        f"First non-system message must be USER, got {non_sys_messages[0].role.value}"
                    )

            prev_role: Optional[Role] = None

            for idx, msg in enumerate(non_sys_messages):
                if msg.role == Role.USER:
                    if sim_pending_calls:
                        raise ContextError(
                            f"Invalid trajectory at message index {idx}: USER message appears while "
                            f"{len(sim_pending_calls)} tool call(s) remain unresolved"
                        )
                    if prev_role == Role.TOOL:
                        raise ContextError(
                            f"Invalid trajectory at message index {idx}: USER message appears immediately after TOOL results"
                        )
                    if prev_role == Role.USER:
                        raise ContextError(
                            f"Invalid trajectory at message index {idx}: consecutive USER messages are not permitted"
                        )

                elif msg.role == Role.ASSISTANT:
                    if sim_pending_calls:
                        raise ContextError(
                            f"Invalid trajectory at message index {idx}: ASSISTANT message appears while "
                            f"{len(sim_pending_calls)} tool call(s) remain unresolved"
                        )
                    if prev_role == Role.ASSISTANT:
                        raise ContextError(
                            f"Invalid trajectory at message index {idx}: consecutive ASSISTANT messages are not permitted"
                        )

                    sim_fulfilled_ids.clear()
                    if msg.tool_calls:
                        seen_in_msg: Set[str] = set()
                        for tc in msg.tool_calls:
                            if tc.id is not None:
                                if not tc.id.strip():
                                    raise ContextError("Tool call id cannot be empty or whitespace-only")
                                if tc.id != tc.id.strip():
                                    raise ContextError(
                                        f"Tool call id '{tc.id}' cannot have leading or trailing whitespace"
                                    )
                                if tc.id in seen_in_msg:
                                    raise ContextError(
                                        f"Duplicate tool call id '{tc.id}' within assistant message at index {idx}"
                                    )
                                seen_in_msg.add(tc.id)
                        sim_pending_calls = copy.deepcopy(msg.tool_calls)

                elif msg.role == Role.TOOL:
                    if not sim_pending_calls:
                        raise ContextError(
                            f"Invalid trajectory at message index {idx}: TOOL message appears without pending tool calls"
                        )

                    if msg.tool_call_id is not None:
                        if not msg.tool_call_id.strip():
                            raise ContextError(
                                f"tool_call_id cannot be whitespace at message index {idx}"
                            )
                        if msg.tool_call_id != msg.tool_call_id.strip():
                            raise ContextError(
                                f"tool_call_id '{msg.tool_call_id}' cannot have leading or trailing whitespace at message index {idx}"
                            )
                        call_id = msg.tool_call_id
                        if call_id in sim_fulfilled_ids:
                            raise ContextError(
                                f"Duplicate tool result for tool call id '{call_id}' at message index {idx}"
                            )

                        match_idx = None
                        for p_idx, tc in enumerate(sim_pending_calls):
                            if tc.id == call_id:
                                match_idx = p_idx
                                break

                        if match_idx is None:
                            raise ContextError(
                                f"Unknown or unexpected tool call id '{call_id}' at message index {idx}: not found in pending calls"
                            )

                        matched_tc = sim_pending_calls.pop(match_idx)
                        if matched_tc.function.name != msg.tool_name:
                            raise ContextError(
                                f"Tool name mismatch at message index {idx}: "
                                f"expected '{matched_tc.function.name}', got '{msg.tool_name}'"
                            )
                        sim_fulfilled_ids.add(matched_tc.id)
                    else:
                        matching_indices = [
                            p_idx for p_idx, tc in enumerate(sim_pending_calls)
                            if tc.function.name == msg.tool_name
                        ]
                        if len(matching_indices) == 0:
                            raise ContextError(
                                f"Tool name mismatch at message index {idx}: unexpected tool '{msg.tool_name}'"
                            )
                        if len(matching_indices) > 1:
                            raise ContextError(
                                f"Ambiguous tool call match at message index {idx} for '{msg.tool_name}'"
                            )
                        matched_tc = sim_pending_calls[matching_indices[0]]
                        if matched_tc.id is not None and matched_tc.id.strip():
                            raise ContextError(
                                f"Inconsistent tool result at message index {idx}: pending tool call "
                                f"'{matched_tc.function.name}' requires tool_call_id '{matched_tc.id}', "
                                f"but tool message has no tool_call_id"
                            )
                        sim_pending_calls.pop(matching_indices[0])

                else:
                    raise ContextError(f"Unexpected role {msg.role.value} in conversation history")

                prev_role = msg.role

            # Reconstruct and validate pending_tool_calls from serialized data
            raw_pending = data.get("pending_tool_calls", [])
            pending_tool_calls: List[ToolCall] = []
            if raw_pending is not None:
                if not isinstance(raw_pending, list):
                    raise ContextError("Serialized pending_tool_calls must be a list")
                for idx, raw_tc in enumerate(raw_pending):
                    if not isinstance(raw_tc, dict):
                        raise ContextError(f"Serialized pending tool call at index {idx} must be a dictionary")
                    try:
                        tc_obj = ToolCall.model_validate(raw_tc)
                    except ValidationError as err:
                        raise ContextError(
                            f"Malformed pending tool call at index {idx}: {err}", cause=err
                        ) from err
                    if tc_obj.id is not None:
                        if not tc_obj.id.strip() or tc_obj.id != tc_obj.id.strip():
                            raise ContextError(
                                f"Pending tool call id '{tc_obj.id}' cannot have whitespace or be empty"
                            )
                    pending_tool_calls.append(tc_obj)

            # Reconstruct and validate fulfilled_tool_call_ids from serialized data
            raw_fulfilled = data.get("fulfilled_tool_call_ids", [])
            fulfilled_ids: Set[str] = set()
            if raw_fulfilled is not None:
                if not isinstance(raw_fulfilled, list):
                    raise ContextError("Serialized fulfilled_tool_call_ids must be a list")
                seen_fulfilled: Set[str] = set()
                for idx, item in enumerate(raw_fulfilled):
                    if not isinstance(item, str) or not item.strip():
                        raise ContextError(
                            f"Serialized fulfilled_tool_call_ids at index {idx} must be a non-empty string"
                        )
                    if item != item.strip():
                        raise ContextError(
                            f"Fulfilled tool call id '{item}' cannot have leading or trailing whitespace"
                        )
                    if item in seen_fulfilled:
                        raise ContextError(
                            f"Duplicate fulfilled tool call id '{item}' in serialized data"
                        )
                    seen_fulfilled.add(item)
                fulfilled_ids = seen_fulfilled

            # Invariant check 2: No tool call can be both pending and fulfilled
            for tc in pending_tool_calls:
                if tc.id and tc.id in fulfilled_ids:
                    raise ContextError(
                        f"Inconsistent state: tool call id '{tc.id}' is both pending and fulfilled"
                    )

            # Invariant check 3: Pending tool calls must match trajectory unresolved calls
            if len(pending_tool_calls) != len(sim_pending_calls):
                raise ContextError(
                    f"Inconsistent pending tool calls: serialized has {len(pending_tool_calls)}, "
                    f"but trajectory requires {len(sim_pending_calls)}"
                )

            for p_tc, s_tc in zip(pending_tool_calls, sim_pending_calls):
                if p_tc != s_tc:
                    raise ContextError(
                        f"Inconsistent pending tool call: expected {s_tc}, got {p_tc}"
                    )

            # Invariant check 4: Fulfilled IDs must match trajectory fulfillment
            if fulfilled_ids != sim_fulfilled_ids:
                raise ContextError(
                    f"Inconsistent fulfilled_tool_call_ids: serialized has {fulfilled_ids}, "
                    f"but trajectory fulfilled {sim_fulfilled_ids}"
                )

        except ContextError:
            raise
        except Exception as err:
            raise ContextError(f"Malformed serialized data: {err}", cause=err) from err

        ctx = cls(
            session_id=session_id,
            max_messages=max_messages,
            max_tool_output_chars=max_tool_output_chars,
        )
        ctx._messages = reconstructed_messages
        ctx._pending_tool_calls = pending_tool_calls
        ctx._fulfilled_tool_call_ids = fulfilled_ids
        return ctx
