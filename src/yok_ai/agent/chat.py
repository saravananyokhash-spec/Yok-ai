"""Interactive multi-turn conversational chat session for YOK AI."""

import sys
from typing import Optional, TextIO

from yok_ai.agent.context import ConversationContext
from yok_ai.config import Settings
from yok_ai.exceptions import (
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.types import GenerationRequest, Message, Role


class ChatSession:
    """Manages an interactive multi-turn conversation session with an LLM provider.

    Enforces transactional turn execution: conversation history is only mutated
    after an assistant response is successfully generated, validated, and verified
    to contain no unexpected tool calls or empty output.
    """

    def __init__(
        self,
        provider: LLMProvider,
        settings: Settings,
        context: Optional[ConversationContext] = None,
        input_stream: Optional[TextIO] = None,
        output_stream: Optional[TextIO] = None,
    ) -> None:
        """Initialize a new ChatSession.

        Args:
            provider: Configured and initialized LLM provider instance.
            settings: Validated application configuration settings.
            context: Optional conversation context. Creates default context if None.
            input_stream: Optional input stream for user text (defaults to sys.stdin).
            output_stream: Optional output stream for session messages (defaults to sys.stdout).
        """
        self.provider = provider
        self.settings = settings
        self.context = context if context is not None else ConversationContext()
        self._input_stream = input_stream if input_stream is not None else sys.stdin
        self._output_stream = output_stream if output_stream is not None else sys.stdout

    def _read_input(self, prompt: str = "you> ") -> str:
        """Prompt for and read user input from the configured input stream.

        Raises:
            EOFError: If the input stream is closed or exhausted.
            KeyboardInterrupt: If interrupted by the user.
        """
        if self._input_stream is sys.stdin and self._output_stream is sys.stdout:
            return input(prompt)

        self._output_stream.write(prompt)
        self._output_stream.flush()
        line = self._input_stream.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")

    def _write_output(self, text: str = "", end: str = "\n") -> None:
        """Write text to the output stream and flush immediately."""
        self._output_stream.write(text + end)
        self._output_stream.flush()

    def _display_banner(self) -> None:
        """Display welcoming banner showing application name, model, and endpoint."""
        app_name = self.settings.app_name
        model_name = self.settings.model_name
        endpoint = getattr(
            self.provider,
            "base_url",
            getattr(self.settings, "ollama_base_url", "local"),
        )
        banner = (
            "==================================================\n"
            f"{app_name} - Interactive Chat\n"
            f"Model:    {model_name}\n"
            f"Endpoint: {endpoint}\n"
            "Type /help for available commands, /exit to quit.\n"
            "=================================================="
        )
        self._write_output(banner)

    def _handle_slash_command(self, command: str) -> bool:
        """Process a slash command.

        Returns:
            True if the session should exit, False otherwise.
        """
        cmd = command.strip().lower()
        if cmd == "/help":
            help_text = (
                "Available commands:\n"
                "  /help   - Display available commands\n"
                "  /clear  - Clear conversation turns while preserving system prompt\n"
                "  /exit   - Exit session\n"
                "  /quit   - Exit session"
            )
            self._write_output(help_text)
            return False
        elif cmd == "/clear":
            self.context.clear()
            self._write_output("Conversation history cleared.")
            return False
        elif cmd in ("/exit", "/quit"):
            self._write_output("Goodbye!")
            return True
        else:
            self._write_output(
                f"Unknown command '{command.strip()}'. Type /help for available commands."
            )
            return False

    def _execute_turn(self, user_input: str) -> None:
        """Execute a conversational turn transactionally.

        History is only modified after the provider returns a valid text response
        with no unexpected tool calls or empty content.
        """
        history = self.context.get_messages()

        user_msg = Message(role=Role.USER, content=user_input)
        request_messages = list(history) + [user_msg]
        request = GenerationRequest(messages=request_messages)

        try:
            response = self.provider.generate(request)
        except ProviderConnectionError as err:
            self._write_output(
                f"\nError: Could not connect to provider ({err.message}). "
                "Please verify that the configured LLM provider is available."
            )
            return
        except ModelResponseError as err:
            self._write_output(
                f"\nError: Model response error ({err.message}). Turn aborted."
            )
            return
        except ProviderError as err:
            self._write_output(
                f"\nError: Provider error ({err.message}). Turn aborted."
            )
            return
        except KeyboardInterrupt:
            raise

        # Response validation
        if response.has_tool_calls or (response.tool_calls and len(response.tool_calls) > 0):
            self._write_output(
                "\nError: Model returned unexpected tool calls in chat mode. Turn aborted."
            )
            return

        if not response.content or not response.content.strip():
            self._write_output(
                "\nError: Model returned an empty response. Turn aborted."
            )
            return

        # Commit to context only after successful generation and validation
        self.context.add_user_message(user_input)
        self.context.add_assistant_message(content=response.content)

        # Display assistant response
        self._write_output(f"\nyok> {response.content}\n")

    def run(self) -> None:
        """Run the interactive chat session loop."""
        self._display_banner()

        while True:
            try:
                raw_input = self._read_input("you> ")
            except KeyboardInterrupt:
                self._write_output("\nSession interrupted. Exiting.")
                break
            except EOFError:
                self._write_output("\nGoodbye!")
                break

            user_input = raw_input.strip()
            if not user_input:
                continue

            if user_input.startswith("/"):
                should_exit = self._handle_slash_command(user_input)
                if should_exit:
                    break
                continue

            try:
                self._execute_turn(user_input)
            except KeyboardInterrupt:
                self._write_output("\nSession interrupted. Exiting.")
                break

