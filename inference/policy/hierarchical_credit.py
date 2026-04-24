from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence


class SchedulerHierarchicalCredit:
    def __init__(self, config: Optional[Dict[str, Any]] = None, gamma: float = 0.99) -> None:
        self.config = dict(config or {})
        self.enabled = bool(self.config.get("enabled", False))
        self.train_scheduler = bool(self.config.get("train_scheduler", False))
        self.progress_bonus = float(self.config.get("progress_bonus", 0.05))
        self.stagnation_penalty = float(self.config.get("stagnation_penalty", 0.05))
        self.cost_scale = float(self.config.get("cost_scale", 1.0))
        self.export_transition_log = bool(self.config.get("export_transition_log", True))
        self.filename_prefix = str(self.config.get("filename_prefix", "hierarchical_credit_path")).strip() or "hierarchical_credit_path"
        self.max_summary_chars = int(self.config.get("max_summary_chars", 240))
        self.gamma = float(gamma)

    def build_execution_outcome(self, action: Any) -> Dict[str, Any]:
        return {
            "agent_role": str(getattr(action, "agent_role", "") or ""),
            "action_name": str(getattr(action, "action", {}).get("action", "") or ""),
            "action_parameter": self._summarize_text(getattr(action, "action", {}).get("parameter"), limit=120),
            "success": self._normalize_success(getattr(action, "success", False)),
            "tokens": self._to_float(getattr(action, "tokens", 0.0)),
            "cost": self._to_float(getattr(action, "cost", 0.0)),
            "step_data_summary": self._summarize_text(getattr(action, "result", {}).get("step_data"), limit=self.max_summary_chars),
            "answer_summary": self._clean_answer(getattr(action, "result", {}).get("answer")),
        }

    def annotate_trajectory(
        self,
        trajectory: Sequence[Dict[str, Any]],
        global_info=None,
        path_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not trajectory:
            return {"records": [], "summary": self.empty_summary()}

        records: List[Dict[str, Any]] = []
        hierarchical_rewards: List[float] = []

        for step_index, step in enumerate(trajectory):
            scheduler_state = copy.deepcopy(step.get("scheduler_state") or step.get("state_snapshot") or {})
            next_scheduler_state = copy.deepcopy(step.get("next_scheduler_state") or scheduler_state)
            execution_outcome = copy.deepcopy(step.get("execution_outcome") or {})
            selected_agent = str(step.get("selected_agent") or step.get("action") or "")
            candidate_agents = list(step.get("candidate_agents", []))
            selected_confidence = self._to_float(step.get("selected_confidence", 0.0))

            progress_flag = self._compute_progress_flag(step)
            stagnation_flag, failure_type = self._compute_stagnation(step, trajectory, step_index)
            base_reward = self._to_float(step.get("reward", 0.0))
            step_reward = (
                base_reward * self.cost_scale
                + (self.progress_bonus if progress_flag else 0.0)
                - (self.stagnation_penalty if stagnation_flag else 0.0)
            )
            hierarchical_rewards.append(step_reward)

            credit_record = {
                "t": step_index,
                "path_id": path_id if path_id is not None else step.get("path_id"),
                "scheduler_state": scheduler_state,
                "selected_agent": selected_agent,
                "candidate_agents": candidate_agents,
                "selected_confidence": selected_confidence,
                "execution_outcome": execution_outcome,
                "next_scheduler_state": next_scheduler_state,
                "credit": {
                    "base_reward": base_reward,
                    "step_reward": step_reward,
                    "progress_flag": bool(progress_flag),
                    "stagnation_flag": bool(stagnation_flag),
                    "failure_type": failure_type,
                },
            }
            records.append(credit_record)

        returns = self._discounted_returns(hierarchical_rewards)
        advantages = self._advantages_from_returns(returns)

        for record, return_value, advantage in zip(records, returns, advantages):
            record["credit"]["return"] = return_value
            record["credit"]["advantage"] = advantage

        for step, record in zip(trajectory, records):
            step["hierarchical_credit"] = copy.deepcopy(record["credit"])

        summary = self._summarize_records(records)

        if self.enabled and self.export_transition_log and global_info is not None:
            self._export_records(records, global_info.workpath, path_id if path_id is not None else getattr(global_info, "path_id", -1))

        return {"records": records, "summary": summary}

    def empty_summary(self) -> Dict[str, Any]:
        return {
            "high_level_steps": 0,
            "progress_steps": 0,
            "stagnation_steps": 0,
            "progress_ratio": 0.0,
            "stagnation_ratio": 0.0,
            "avg_high_level_return": 0.0,
            "failure_types": {},
        }

    def _summarize_records(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not records:
            return self.empty_summary()

        high_level_steps = len(records)
        progress_steps = sum(1 for record in records if record.get("credit", {}).get("progress_flag"))
        stagnation_steps = sum(1 for record in records if record.get("credit", {}).get("stagnation_flag"))
        avg_high_level_return = sum(self._to_float(record.get("credit", {}).get("return", 0.0)) for record in records) / max(high_level_steps, 1)

        failure_types: Dict[str, int] = {}
        for record in records:
            failure_type = str(record.get("credit", {}).get("failure_type", "") or "").strip()
            if not failure_type or failure_type == "none":
                continue
            failure_types[failure_type] = failure_types.get(failure_type, 0) + 1

        return {
            "high_level_steps": high_level_steps,
            "progress_steps": progress_steps,
            "stagnation_steps": stagnation_steps,
            "progress_ratio": progress_steps / max(high_level_steps, 1),
            "stagnation_ratio": stagnation_steps / max(high_level_steps, 1),
            "avg_high_level_return": avg_high_level_return,
            "failure_types": failure_types,
        }

    def _compute_progress_flag(self, step: Dict[str, Any]) -> bool:
        outcome = step.get("execution_outcome") or {}
        if not self._normalize_success(outcome.get("success")):
            return False

        scheduler_state = step.get("scheduler_state") or step.get("state_snapshot") or {}
        next_scheduler_state = step.get("next_scheduler_state") or {}

        previous_state = scheduler_state.get("state", {})
        next_state = next_scheduler_state.get("state", {})

        previous_answers = self._normalize_text_list(previous_state.get("recent_answers", []))
        next_answers = self._normalize_text_list(next_state.get("recent_answers", []))
        previous_reasoning = self._normalize_text_list(previous_state.get("reasoning_results", []))
        next_reasoning = self._normalize_text_list(next_state.get("reasoning_results", []))
        previous_tools = self._normalize_text_list(previous_state.get("tool_results", []))
        next_tools = self._normalize_text_list(next_state.get("tool_results", []))

        gained_answer = len(set(next_answers) - set(previous_answers)) > 0
        gained_reasoning = len(next_reasoning) > len(previous_reasoning)
        gained_tool = len(next_tools) > len(previous_tools)

        return bool(gained_answer or gained_reasoning or gained_tool)

    def _compute_stagnation(
        self,
        step: Dict[str, Any],
        trajectory: Sequence[Dict[str, Any]],
        step_index: int,
    ) -> tuple[bool, str]:
        outcome = step.get("execution_outcome") or {}
        if not self._normalize_success(outcome.get("success")):
            return True, "execution_failure"

        if self._compute_progress_flag(step):
            previous_outcome = trajectory[step_index - 1].get("execution_outcome") if step_index > 0 else None
            if not previous_outcome:
                return False, "none"
            current_name = str(outcome.get("action_name", "") or "").strip()
            current_parameter = str(outcome.get("action_parameter", "") or "").strip()
            previous_name = str(previous_outcome.get("action_name", "") or "").strip()
            previous_parameter = str(previous_outcome.get("action_parameter", "") or "").strip()
            if current_name and current_name == previous_name and current_parameter == previous_parameter:
                return True, "duplicate_action"
            return False, "none"

        current_name = str(outcome.get("action_name", "") or "").strip()
        current_parameter = str(outcome.get("action_parameter", "") or "").strip()
        if step_index > 0:
            previous_outcome = trajectory[step_index - 1].get("execution_outcome") or {}
            previous_name = str(previous_outcome.get("action_name", "") or "").strip()
            previous_parameter = str(previous_outcome.get("action_parameter", "") or "").strip()
            if current_name and current_name == previous_name and current_parameter == previous_parameter:
                return True, "duplicate_action"
        return True, "no_new_information"

    def _discounted_returns(self, rewards: Sequence[float]) -> List[float]:
        returns: List[float] = []
        running_return = 0.0
        for reward in reversed(list(rewards)):
            running_return = float(reward) + self.gamma * running_return
            returns.insert(0, running_return)
        return returns

    def _advantages_from_returns(self, returns: Sequence[float]) -> List[float]:
        if not returns:
            return []
        mean_return = sum(returns) / len(returns)
        return [float(value - mean_return) for value in returns]

    def _export_records(self, records: Sequence[Dict[str, Any]], workpath: str, path_id: int) -> None:
        if not workpath:
            return
        os.makedirs(workpath, exist_ok=True)
        target_path = os.path.join(workpath, f"{self.filename_prefix}_{path_id}.jsonl")
        with open(target_path, "w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _summarize_text(self, text: Any, limit: int = 240) -> str:
        if text is None:
            return ""
        normalized = str(text).strip().replace("\n", " ")
        if len(normalized) <= limit:
            return normalized
        return normalized[:limit] + "..."

    def _clean_answer(self, answer: Any) -> str:
        if answer is None:
            return ""
        text = str(answer).strip()
        text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
        text = text.replace("<think>", "").replace("</think>", "").strip()
        text = text.strip("`").strip()
        return self._summarize_text(text, limit=160)

    def _normalize_text_list(self, values: Sequence[Any]) -> List[str]:
        return [self._summarize_text(value, limit=160) for value in values if str(value).strip()]

    def _normalize_success(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() == "success"

    def _to_float(self, value: Any) -> float:
        try:
            if hasattr(value, "item"):
                return float(value.item())
            return float(value)
        except Exception:
            return 0.0
