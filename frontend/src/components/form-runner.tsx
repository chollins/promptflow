import { useEffect, useMemo, useState } from "react";
import DynamicForm, { type PromptForm } from "@/components/DynamicForm";
import { Button, Card } from "@/components/ui-kit";
import { apiGet, apiPost } from "@/lib/api";
import { logActivity } from "@/lib/activity";
import { RotateCcw, Zap, BookmarkCheck } from "lucide-react";
import { toast } from "sonner";
import { ExportDropdown } from "@/components/export-dropdown";
import { FormattedResultView } from "@/components/formatted-result-view";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useFavoriteModels, sortModelsWithFavorites, getDefaultModelId, getFavoriteModelIds, INITIAL_DEFAULT_MODELS } from "@/lib/favorite-models";

type FormExecuteResult = {
  form_id: string;
  prompt: string;
  result: string;
  values: Record<string, string>;
  debug?: FormExecutionDebug | null;
  diagnostic_capabilities?: string[];
};

export type FormExecutionDebug = {
  input_sources?: Array<{
    field_id: string;
    label: string;
    source_type: string;
    source_name: string;
    path: string;
    value: unknown;
  }>;
  prompt_template?: { system: string; user: string } | null;
  resolved_prompt?: { system: string; user: string } | null;
  model_configuration?: Record<string, unknown> | null;
  output_schema?: unknown;
  raw_response?: unknown;
  execution_details?: Record<string, unknown> | null;
  runtime_state?: Record<string, unknown> | null;
};

export type FormRunnerSnapshot = {
  form: PromptForm;
  values: Record<string, string>;
  prompt: string;
  result: string;
  debug: FormExecutionDebug | null;
  diagnostic_capabilities: string[];
};

type FormRunnerProps = {
  formId: string;
  onDebugSnapshot?: (snapshot: FormRunnerSnapshot | null) => void;
};


export function FormRunner({ formId, onDebugSnapshot }: FormRunnerProps) {
  const [form, setForm] = useState<PromptForm | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [prompt, setPrompt] = useState("");
  const [result, setResult] = useState("");
  const [debug, setDebug] = useState<FormExecutionDebug | null>(null);
  const [diagnosticCapabilities, setDiagnosticCapabilities] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [isExecuted, setIsExecuted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { favoriteIds } = useFavoriteModels();
  const [selectedModel, setSelectedModel] = useState<string>(() => getDefaultModelId());
  const [hasUserSelectedModel, setHasUserSelectedModel] = useState(false);
  const [modelsList, setModelsList] = useState<Array<{ id: string; name: string; provider: string; category: string; custom_label?: string | null }>>(INITIAL_DEFAULT_MODELS);

  const prioritizedModels = useMemo(() => {
    return sortModelsWithFavorites(modelsList, favoriteIds);
  }, [modelsList, favoriteIds]);

  const configuredModel = useMemo(() => {
    if (!form?.model) return null;
    const provider = form.model.provider || "openai";
    const name = form.model.name || "gpt-4o-mini";
    const matchingModel = modelsList.find(
      (model) => model.provider === provider && (model.id === name || model.name === name),
    );
    return matchingModel || {
      id: name,
      name,
      provider,
      category: provider === "leonardo" ? "image" : "text",
    };
  }, [form, modelsList]);

  const selectableModels = useMemo(() => {
    if (!configuredModel || modelsList.some((model) => model.id === configuredModel.id)) {
      return prioritizedModels;
    }
    return [configuredModel, ...prioritizedModels];
  }, [configuredModel, modelsList, prioritizedModels]);

  // Default to favorite model if there is one; if no favorite, default to gpt-4o
  useEffect(() => {
    if (!hasUserSelectedModel) {
      setSelectedModel(configuredModel?.id || getDefaultModelId(favoriteIds, modelsList));
    }
  }, [favoriteIds, modelsList, hasUserSelectedModel, configuredModel]);

  useEffect(() => {
    Promise.all([
      apiGet<{ models: Array<{ id: string; name: string; provider: string; category: string; custom_label?: string | null }>; labels?: Record<string, string> }>("/models").catch(() => null),
      apiGet<{ labels?: Record<string, string> }>("/organization/model-labels").catch(() => null),
    ]).then(([modelsRes, labelsRes]) => {
      const models = modelsRes?.models || [];
      if (models.length > 0) {
        const labelsMap: Record<string, string> = {
          ...(modelsRes?.labels || {}),
          ...(labelsRes?.labels || {}),
        };
        const enriched = models.map((m) => ({
          ...m,
          custom_label: m.custom_label || labelsMap[m.id] || null,
        }));
        setModelsList(enriched);
      }
    });
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setHasUserSelectedModel(false);
    apiGet<PromptForm>(`/forms/${formId}`)
      .then((data) => {
        if (!active) return;
        setForm(data);
        logActivity("viewed form", data.name);
        setIsExecuted(false);
        setDebug(null);
        setDiagnosticCapabilities([]);
        const next: Record<string, string> = {};
        for (const field of data.fields) {
          next[field.id] = field.type === "checkbox" ? "false" : (field.default ?? "");
        }
        setValues(next);
      })
      .catch((err: Error) => active && setError(err.message))
      .finally(() => active && setLoading(false));

    return () => {
      active = false;
    };
  }, [formId]);

  async function runForm(nextValues: Record<string, string>) {
    if (!form) return;
    setRunning(true);
    setError(null);
    setValues(nextValues);
    try {
      const targetFormId = formId || form.id;
      const selected = modelsList.find((model) => model.id === selectedModel) || configuredModel;
      const response = await apiPost<FormExecuteResult>(
        `/forms/${targetFormId}/execute`,
        {
          values: nextValues,
          model_override: selected ? {
            provider: selected.provider,
            name: selected.id,
            temperature: form.model?.temperature,
          } : undefined,
        },
      );

      setPrompt(response.prompt);
      setResult(response.result);
      setDebug(response.debug ?? null);
      setDiagnosticCapabilities(response.diagnostic_capabilities ?? []);
      setIsExecuted(true);
      logActivity("executed form", form.name);

    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to execute form");
    } finally {
      setRunning(false);
    }
  }

  useEffect(() => {
    if (!onDebugSnapshot) return;
    if (!form) {
      onDebugSnapshot(null);
      return;
    }
    onDebugSnapshot({
      form,
      values,
      prompt,
      result,
      debug,
      diagnostic_capabilities: diagnosticCapabilities,
    });
  }, [onDebugSnapshot, form, values, prompt, result, debug, diagnosticCapabilities]);

  if (loading) {
    return <Card className="p-5">Loading form...</Card>;
  }

  if (error) {
    return <Card className="p-5 text-sm text-red-600">{error}</Card>;
  }

  if (!form) {
    return <Card className="p-5">Form not found.</Card>;
  }

  const hasRequiredValues = form.fields
    .filter((field) => field.required)
    .every((field) => {
      const value = values[field.id];
      return value !== undefined && value.trim() !== "";
    });

  return (
    <div className="min-w-0 space-y-4 sm:space-y-6">
      <Card className="min-w-0 p-4 sm:p-5">
        <DynamicForm
          form={form}
          values={values}
          onValuesChange={setValues}
        />

        <div className="flex flex-col items-stretch gap-2 pt-2 sm:flex-row sm:items-center">
          <Select
            value={selectedModel}
            onValueChange={(val) => {
              setSelectedModel(val);
              setHasUserSelectedModel(true);
            }}
          >
            <SelectTrigger className="w-full min-w-0 max-w-full h-10 text-xs [&>span]:flex [&>span]:items-center [&>span]:gap-1.5 [&>span]:truncate sm:w-auto sm:min-w-[190px] sm:max-w-[320px]">
              <SelectValue placeholder="Model">
                {(() => {
                  const selectedObj = selectableModels.find((m) => m.id === selectedModel);
                  if (!selectedObj) return undefined;
                  const isFav = favoriteIds.includes(selectedModel);
                  return (
                    <span className="flex items-center gap-1.5 truncate">
                      {isFav && <span className="text-amber-500 font-bold shrink-0">★</span>}
                      {selectedObj.custom_label ? (
                        <span className="flex items-center gap-1.5 truncate">
                          <span className="font-semibold text-foreground truncate">
                            {selectedObj.custom_label}
                          </span>
                          <span className="text-muted-foreground text-[10px] shrink-0 font-normal">
                            ({selectedObj.name})
                          </span>
                        </span>
                      ) : (
                        <span className="font-medium text-foreground truncate">{selectedObj.name}</span>
                      )}
                    </span>
                  );
                })()}
              </SelectValue>
            </SelectTrigger>
            <SelectContent className="max-h-60 overflow-y-auto">
              {selectableModels.map((m) => {
                const isFav = favoriteIds.includes(m.id);
                const displayTitle = m.custom_label ? `${m.custom_label} (${m.name})` : m.name;
                return (
                  <SelectItem
                    key={m.id}
                    value={m.id}
                    textValue={displayTitle}
                  >
                    <div className="flex items-center justify-between gap-2 py-0.5 w-full">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {isFav && <span className="text-amber-500 font-bold shrink-0">★</span>}
                        {m.custom_label ? (
                          <span className="flex items-center gap-1.5 min-w-0">
                            <span className="font-semibold text-foreground truncate">{m.custom_label}</span>
                            <span className="text-muted-foreground text-[10px] shrink-0">({m.name})</span>
                            <span className="px-1.5 py-0.2 rounded text-[9px] bg-emerald-500/10 text-emerald-700 dark:text-emerald-400 border border-emerald-500/20 font-medium shrink-0">
                              Org Label
                            </span>
                          </span>
                        ) : (
                          <span className="truncate">{m.name}</span>
                        )}
                      </div>
                      <span className="text-muted-foreground text-[10px] font-mono uppercase shrink-0 pl-1">
                        [{m.provider}]
                      </span>
                    </div>
                  </SelectItem>
                );
              })}
            </SelectContent>
          </Select>

          <Button
            variant="primary"
            onClick={() => void runForm(values)}
            disabled={running || !hasRequiredValues}
            className="w-full justify-center gap-2 bg-black text-white hover:bg-black/90 sm:w-auto"
          >
            {running ? (
              <>
                <span className="h-4 w-4 animate-spin rounded-full border-2 border-current border-t-transparent" />
                Running...
              </>
            ) : isExecuted ? (
              <>
                <RotateCcw className="h-4 w-4" />
                Execute again
              </>
            ) : (
              <>
                <Zap className="h-4 w-4" />
                Execute
              </>
            )}
          </Button>
        </div>
      </Card>

      {prompt && (
        <Card className="min-w-0 p-4 sm:p-5">
          <div className="text-sm font-medium">Rendered prompt</div>
          <pre className="mt-3 max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-muted p-3 text-sm sm:p-4">
            {prompt}
          </pre>
        </Card>
      )}

      {result && (
        <Card className="min-w-0 space-y-3 p-4 sm:p-5">
          <div className="flex flex-col items-start justify-between gap-2 sm:flex-row sm:items-center">
            <div className="text-sm font-medium">LLM result</div>
            <div className="flex items-center gap-2">
              <ExportDropdown title={form?.name || "Form Output"} text={result} />
              <Button
                size="sm"
                variant="secondary"
                className="gap-1.5 text-xs"
                onClick={async () => {
                  try {
                    await apiPost("/saved-results", {
                      source_type: "form",
                      source_id: form?.id || formId,
                      source_name: form?.name || "Form Output",
                      input_summary: values,
                      output_text: result,
                    });
                    toast.success("Output saved to Saved Results!");
                  } catch (e: any) {
                    toast.error(e.message || "Failed to save output");
                  }
                }}
              >
                <BookmarkCheck className="h-3.5 w-3.5" />
                Save Result
              </Button>
            </div>
          </div>
          <div className="min-w-0 overflow-hidden rounded-lg border border-border bg-background p-3 sm:p-4">
            <FormattedResultView content={result} />
          </div>
        </Card>
      )}
    </div>
  );
}
