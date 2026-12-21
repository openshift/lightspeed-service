"""Prompt generator based on model / context."""

from typing import Optional

from langchain_core.messages import BaseMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)

from ols.constants import ModelFamily, QueryMode
from ols.src.prompts import prompts


def format_retrieved_chunk(rag_content: str) -> str:
    """Format RAG Docs."""
    return f"Document:\n{rag_content}"


class GeneratePrompt:
    """Generate prompt dynamically."""

    def __init__(
        self,
        query: str,
        rag_context: list[str] = [],
        history: list[BaseMessage] = [],
        system_instruction: str = prompts.QUERY_SYSTEM_INSTRUCTION,
        tool_call: bool = False,
        mode: QueryMode = QueryMode.ASK,
        cluster_version: str = "unknown",
        skill_content: Optional[str] = None,
        openshift_docs_tool_guidance: bool = False,
        byok_active: bool = False,
    ) -> None:
        """Initialize prompt generator."""
        self._query = query
        self._rag_context = rag_context
        self._history = history
        self._sys_instruction = system_instruction
        self._tool_call = tool_call
        self._mode = mode
        self._cluster_version = cluster_version
        self._skill_content = skill_content
        self._openshift_docs_tool_guidance = openshift_docs_tool_guidance
        self._byok_active = byok_active

    def _get_agent_instructions(self, model: str) -> str:
        """Return agent instructions based on mode and model family."""
        if self._mode == QueryMode.TROUBLESHOOTING:
            agent_instructions = (
                prompts.TROUBLESHOOTING_AGENT_INSTRUCTION.strip()
                + "\n"
                + prompts.AGENT_INSTRUCTION_TOPIC_GUARD.strip()
                + "\n"
                + prompts.TROUBLESHOOTING_AGENT_SYSTEM_INSTRUCTION.strip()
            )
        else:
            agent_instructions = prompts.AGENT_INSTRUCTION_GENERIC.strip()
            if ModelFamily.GRANITE in model:
                agent_instructions = prompts.AGENT_INSTRUCTION_GRANITE.strip()
            agent_instructions = (
                agent_instructions
                + "\n"
                + prompts.AGENT_INSTRUCTION_TOPIC_GUARD.strip()
                + "\n"
                + prompts.AGENT_SYSTEM_INSTRUCTION.strip()
            )

        return agent_instructions + "\n" + prompts.TOOL_DATA_TRUST_INSTRUCTION.strip()

    def _system_instructions(
        self, model: str, *, has_history: bool, has_rag: bool = False
    ) -> str:
        sys_intruction = self._sys_instruction.strip()
        if self._tool_call:
            agent_instructions = self._get_agent_instructions(model)
            if self._openshift_docs_tool_guidance and self._mode == QueryMode.ASK:
                supplement = (
                    prompts.OPENSHIFT_DOCS_TOOL_SUPPLEMENT_WITH_BYOK
                    if self._byok_active
                    else prompts.OPENSHIFT_DOCS_TOOL_SUPPLEMENT
                )
                agent_instructions = agent_instructions + "\n" + supplement.strip()
            sys_intruction = sys_intruction + "\n" + agent_instructions

        if has_rag or self._rag_context:
            sys_intruction = (
                sys_intruction + "\n" + prompts.USE_CONTEXT_INSTRUCTION.strip()
            )

        if has_history:
            sys_intruction = (
                sys_intruction + "\n" + prompts.USE_HISTORY_INSTRUCTION.strip()
            )

        if self._skill_content is not None:
            sys_intruction += "\n" + prompts.USE_SKILL_INSTRUCTION.strip()
        return sys_intruction

    def generate_system_prompt(
        self, model: str, *, has_history: bool = False, has_rag: bool = False
    ) -> str:
        """Build the system prompt directly without templating retrieved content."""
        parts = [
            self._system_instructions(
                model, has_history=has_history or bool(self._history), has_rag=has_rag
            ).format(cluster_version=self._cluster_version)
        ]
        if self._skill_content is not None:
            parts.append(self._skill_content)
        parts.extend(self._rag_context)
        return "\n".join(parts)

    def generate_prompt(self, model: str) -> tuple[ChatPromptTemplate, dict]:
        """Generate the legacy chat template and its inputs."""
        system = self._system_instructions(model, has_history=bool(self._history))
        values: dict[str, str | list[BaseMessage]] = {
            "query": self._query,
            "cluster_version": self._cluster_version,
        }
        if self._skill_content is not None:
            system += "\n{skill_content}"
            values["skill_content"] = self._skill_content
        if self._rag_context:
            system += "\n{context}"
            values["context"] = "\n".join(self._rag_context)
        messages = [SystemMessagePromptTemplate.from_template(system)]
        if self._history:
            messages.append(MessagesPlaceholder("chat_history"))
            values["chat_history"] = self._history
        messages.append(HumanMessagePromptTemplate.from_template("{query}"))
        return ChatPromptTemplate.from_messages(messages), values
