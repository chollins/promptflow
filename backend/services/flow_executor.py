from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from .context_service import ExecutionContext
from .flow_service import get_flow
from .form_service import get_form
from .prompt_executor import LLMExecutionError, execute_prompt
from .prompt_service import render_prompt
from .schemas.prompt_flow import FlowStep, OutputSettings, PromptFlow
from .schemas.prompt_form import ModelSettings, PromptForm


def resolve_effective_model(
    flow: PromptFlow | None,
    form: PromptForm,
    model_override: dict | ModelSettings | None = None,
) -> ModelSettings:
    """
    Resolution priority:
    1. Explicit model override passed in request
    2. Explicit step/Form model configuration
    3. Flow-level model configuration
    4. Existing system/default model
    """
    if model_override:
        if isinstance(model_override, dict):
            return ModelSettings.model_validate(model_override)
        return model_override
    fields_set = getattr(form, "model_fields_set", getattr(form, "__fields_set__", set()))
    if form and form.model and ("model" in fields_set):
        return form.model
    if flow and flow.model:
        return flow.model
    if form and form.model:
        return form.model
    return ModelSettings(provider="openai", name="gpt-4o-mini", temperature=0.7)

logger = logging.getLogger(__name__)
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"
_PLACEHOLDER_RE = re.compile(r"\{\{([\w\.]+)\}\}")


class FlowStepNotFoundError(Exception):
    pass


class FlowStepResult(BaseModel):
    id: str
    name: str
    sequence: int
    prompt: str | None = None
    result: str
    completed: bool = True
    next: str | None = None
    output: dict | None = None


class FlowExecuteResponse(BaseModel):
    context: dict = Field(default_factory=dict)
    steps: list[FlowStepResult] = Field(default_factory=list)
    debug: dict | None = None


def _find_step(flow: PromptFlow, step_id: str) -> FlowStep:
    for step in flow.steps:
        if step.id == step_id:
            return step
    raise FlowStepNotFoundError(f"Step '{step_id}' not found in flow '{flow.id}'")


def _build_step_values(
    step: FlowStep,
    user_values: dict,
    context: ExecutionContext,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    values: dict[str, object] = dict(user_values or {})
    input_sources: list[dict[str, object]] = [
        {
            "field_id": key,
            "label": key,
            "source_type": "Current Form Input",
            "source_name": "Current Form Input",
            "path": f"values.{key}",
            "value": str(value),
        }
        for key, value in (user_values or {}).items()
    ]
    for key, value in context.all().items():
        values[key] = value
        input_sources.append(
            {
                "field_id": key,
                "label": key,
                "source_type": "Context Value",
                "source_name": "Execution Context",
                "path": f"context.{key}",
                "value": str(value),
            }
        )
    for prompt_var, context_key in step.input_bindings.items():
        bound = context.get(context_key)
        if bound is not None:
            values[prompt_var] = bound
            input_sources.append(
                {
                    "field_id": prompt_var,
                    "label": prompt_var,
                    "source_type": "Bound Context",
                    "source_name": context_key,
                    "path": f"context.{context_key}",
                    "value": str(bound),
                }
            )
        else:
            logger.warning(
                "Missing context key for binding flow_step=%s prompt_var=%s context_key=%s",
                step.id,
                prompt_var,
                context_key,
            )
    return values, input_sources


def _find_unresolved_placeholders(rendered_prompt: str) -> list[str]:
    return sorted(set(_PLACEHOLDER_RE.findall(rendered_prompt)))


def _render_prompt_with_validation(template: str, values: dict[str, object]) -> str:
    rendered = render_prompt(template, values)
    unresolved = _find_unresolved_placeholders(rendered)
    if unresolved:
        raise LLMExecutionError(f"Unresolved prompt placeholders: {', '.join(unresolved)}")
    return rendered


from .output_handlers import default_registry


def _save_output(flow_id: str, output: OutputSettings, result: str):
    output_dir = OUTPUTS_DIR / flow_id
    output_dir.mkdir(parents=True, exist_ok=True)
    out_results = []
    for fmt in output.formats:
        res = default_registry.process_output(
            handler_name=fmt,
            raw_output=result,
            save_as=output.save_as,
            output_dir=output_dir,
        )
        out_results.append(res)
    return out_results


def _execute_step(
    flow: PromptFlow,
    step: FlowStep,
    user_values: dict,
    context: ExecutionContext,
    *,
    model_override: dict | ModelSettings | None = None,
    diagnostic_capabilities: frozenset[str] | None = None,
    user_id: str | None = None,
    role_name: str | None = None,
) -> tuple[FlowStepResult, dict | None]:
    if diagnostic_capabilities is None:
        diagnostic_capabilities = frozenset()

    started = time.perf_counter()
    started_at = datetime.utcnow()
    form = get_form(step.prompt_form_id)
    effective_model = resolve_effective_model(flow, form, model_override)
    values, input_sources = _build_step_values(step, user_values, context)
    for field in form.fields:
        if field.id not in values or values[field.id] is None or values[field.id] == "":
            field_def = getattr(field, "default", None)
            if field_def is not None and field_def != "":
                values[field.id] = str(field_def)
            else:
                values[field.id] = str(values.get(field.id) or "")
        else:
            val = str(values[field.id])
            if (field.type in ("checkbox", "multiselect") and field.options) or (field.options and "," in val):
                raw_items = [item.strip() for item in val.split(",") if item.strip()]
                opt_values = []
                for opt in field.options:
                    if isinstance(opt, dict):
                        opt_values.append(opt.get("value") or opt.get("label") or "")
                    else:
                        opt_values.append(str(opt))
                ordered_items = sorted(
                    raw_items,
                    key=lambda x: opt_values.index(x) if x in opt_values else 999
                )
                values[field.id] = ", ".join(ordered_items)
    rendered_system_prompt = _render_prompt_with_validation(form.prompt.system, values)
    rendered_prompt = _render_prompt_with_validation(form.prompt.user, values)
    result = execute_prompt(
        system_prompt=rendered_system_prompt,
        user_prompt=rendered_prompt,
        model=effective_model.name,
        temperature=effective_model.temperature,
        provider=effective_model.provider,
    )
    completed_at = datetime.utcnow()

    # Preserve structured JSON output in context even when a form has no
    # explicit output schema. Dynamic step_output fields consume this value.
    parsed_result: object = result
    try:
        clean_result = result.strip()
        if clean_result.startswith("```json"):
            clean_result = clean_result[7:]
        elif clean_result.startswith("```"):
            clean_result = clean_result[3:]
        if clean_result.endswith("```"):
            clean_result = clean_result[:-3]
        parsed_result = json.loads(clean_result.strip())
        if not isinstance(parsed_result, (dict, list)):
            parsed_result = result
    except (json.JSONDecodeError, ValueError) as exc:
        if form.output:
            logger.warning(
                "Structured output parse failed flow=%s step=%s error=%s raw_preview=%r",
                flow.id, step.id, exc, result[:200],
            )
        parsed_result = result

    logger.info(
        "Parsed step output flow=%s step=%s parsed_type=%s keys=%s",
        flow.id, step.id, type(parsed_result).__name__,
        list(parsed_result.keys()) if isinstance(parsed_result, dict) else None,
    )

    if step.output:
        out_results = _save_output(flow.id, step.output, result)
        for out_res in out_results:
            if out_res.success and out_res.output_type == "image" and out_res.data:
                img_url = out_res.data.get("url")
                if img_url:
                    try:
                        parsed_json = json.loads(result) if isinstance(result, str) else {}
                        if isinstance(parsed_json, dict):
                            parsed_json["url"] = img_url
                            parsed_json["type"] = "image"
                            if "artifacts" in out_res.data:
                                parsed_json["artifacts"] = out_res.data["artifacts"]
                            result = json.dumps(parsed_json, indent=2)
                            parsed_result = parsed_json
                        else:
                            parsed_json = {
                                "type": "image",
                                "url": img_url,
                                "prompt": result,
                                "artifacts": out_res.data.get("artifacts", []),
                            }
                            result = json.dumps(parsed_json, indent=2)
                            parsed_result = parsed_json
                    except Exception:
                        pass
        context.set(step.output.save_as, result)

    # Store step result in context so subsequent forms can reference it
    # via data_source: { type: "step_output", step_id: "<step.id>", path: "<key>" }
    context.store_step_result(
        step_id=step.id,
        user_values=user_values or {},
        raw_result=result,
        parsed_result=parsed_result,
    )
    logger.debug(
        "Step output available flow=%s step=%s context_path=steps.%s.output",
        flow.id, step.id, step.id,
    )
    logger.info(
        "Step completed flow=%s step=%s user_id=%s role=%s categories=%s in %.1f ms",
        flow.id,
        step.id,
        user_id or "unknown",
        role_name or "unknown",
        sorted(diagnostic_capabilities) if diagnostic_capabilities else "none",
        (time.perf_counter() - started) * 1000,
    )
    step_result = FlowStepResult(
        id=step.id,
        name=step.name,
        sequence=step.sequence,
        prompt=rendered_prompt if "prompts" in diagnostic_capabilities else None,
        result=result,
        completed=True,
        next=step.next,
        output=step.output.model_dump() if step.output else None,
    )
    debug = {}
    
    if "input_sources" in diagnostic_capabilities:
        debug["input_sources"] = input_sources
    if "prompts" in diagnostic_capabilities:
        debug["prompt_template"] = {
            "system": form.prompt.system,
            "user": form.prompt.user,
        }
        debug["resolved_prompt"] = {
            "system": rendered_system_prompt,
            "user": rendered_prompt,
        }
    if "model" in diagnostic_capabilities:
        debug["model_configuration"] = {
            "provider": effective_model.provider,
            "name": effective_model.name,
            "temperature": effective_model.temperature,
        }
    if "output_schema" in diagnostic_capabilities:
        debug["output_schema"] = {
            "type": "object",
            "properties": {
                field.id: {
                    "label": field.label,
                    "type": field.type,
                    "required": field.required,
                    "description": field.description,
                    "default": field.default,
                    "options": field.options,
                }
                for field in form.fields
            },
            "required": [field.id for field in form.fields if field.required],
        }
    if "raw_response" in diagnostic_capabilities:
        debug["raw_response"] = result
    if "execution" in diagnostic_capabilities:
        debug["execution_details"] = {
            "flow_id": flow.id,
            "step_id": step.id,
            "started_at": started_at.isoformat() + "Z",
            "completed_at": completed_at.isoformat() + "Z",
            "duration_ms": round((completed_at - started_at).total_seconds() * 1000, 2),
            "status": "completed",
            "retry_count": 0,
            "validation_status": "passed",
        }
        debug["runtime_state"] = {
            "status": "completed",
            "current_step": step.id,
            "context": context.all(),
        }
        
    return step_result, (debug if debug else None)


def execute_flow(
    flow_id: str,
    values: dict | None = None,
    context: dict | None = None,
    step_id: str | None = None,
    *,
    model_override: dict | None = None,
    diagnostic_capabilities: frozenset[str] | None = None,
    user_id: str | None = None,
    role_name: str | None = None,
) -> FlowExecuteResponse:
    flow = get_flow(flow_id)
    step = _find_step(flow, step_id) if step_id else sorted(flow.steps, key=lambda item: item.sequence)[0]
    execution_context = ExecutionContext(context)
    step_result, debug = _execute_step(
        flow, step, values or {}, execution_context,
        model_override=model_override,
        diagnostic_capabilities=diagnostic_capabilities,
        user_id=user_id,
        role_name=role_name,
    )
    return FlowExecuteResponse(context=execution_context.all(), steps=[step_result], debug=debug)
