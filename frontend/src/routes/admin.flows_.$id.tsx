import { useNavigate, useParams } from "react-router-dom";
import { useEffect, useState } from "react";
import { ArrowLeft, Database, Edit, GripVertical, Plus, Trash2, Upload } from "lucide-react";
import { AppShell, PageHeader } from "@/components/app-shell";
import { Button, Card, Input } from "@/components/ui-kit";
import { Textarea } from "@/components/ui/textarea";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { apiDelete, apiGet, apiPost, apiPut } from "@/lib/api";
import { logActivity } from "@/lib/activity";
import { toast } from "sonner";
import { FormBuilder } from "@/components/FormBuilder";
import { authService } from "@/lib/auth";
import { getPersonalForms } from "@/lib/personal-forms";

type FormItem = { id: string; name: string; slug: string; created_by_user_id?: string | null };

type FlowStepItem = {
  flow_id: string;
  form_id: string;
  form_name: string | null;
  form_slug: string | null;
  form_created_by_user_id?: string | null;
  step_number: number;
  is_required: boolean;
};

type FlowModelConfig = {
  provider: string;
  name: string;
  temperature: number;
};

type FlowDetail = {
  id: string;
  name: string;
  slug: string;
  description: string | null;
  content_json?: string | null;
  model_configuration?: FlowModelConfig | null;
  is_active: boolean;
  steps: FlowStepItem[];
  scope?: "organization" | "global" | "personal";
  organization_id?: string | null;
  created_by_user_id?: string | null;
};

export default function EditFlowPage() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [detail, setDetail] = useState<FlowDetail | null>(null);
  const [isAdmin, setIsAdmin] = useState(false);
  const [currentUserId, setCurrentUserId] = useState<string | null>(null);
  const [forms, setForms] = useState<FormItem[]>([]);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [contentJson, setContentJson] = useState("");
  const [modelProvider, setModelProvider] = useState("openai");
  const [modelName, setModelName] = useState("gpt-4o-mini");
  const [modelTemp, setModelTemp] = useState(0.7);
  const [isActive, setIsActive] = useState(true);
  const [saving, setSaving] = useState(false);
  const [stepFormId, setStepFormId] = useState("");
  const [stepRequired, setStepRequired] = useState(true);
  const [draggedIndex, setDraggedIndex] = useState<number | null>(null);

  const [modalOpen, setModalOpen] = useState(false);
  const [newFormName, setNewFormName] = useState("");
  const [newFormDesc, setNewFormDesc] = useState("");
  const [newFormJson, setNewFormJson] = useState("{\n  \"id\": \"\",\n  \"name\": \"\",\n  \"description\": \"\",\n  \"version\": \"1.0\",\n  \"fields\": [],\n  \"prompt\": {\n    \"system\": \"\",\n    \"user\": \"\"\n  },\n  \"model\": {\n    \"provider\": \"openai\",\n    \"name\": \"gpt-4o-mini\",\n    \"temperature\": 0.7\n  }\n}");
  const [newFormActive, setNewFormActive] = useState(true);
  const [creatingForm, setCreatingForm] = useState(false);

  async function loadDetail(ownerId: string | null = currentUserId) {
    const data = await apiGet<FlowDetail>(`/admin/flows/${id}`);
    let formData = await apiGet<{ items: FormItem[] }>("/admin/forms");

    // My Forms are browser-local. Copy any missing forms into private database records
    // the first time their owner opens a personal flow, so they can be added as steps.
    if (data.scope === "personal" && ownerId) {
      const existingSlugs = new Set(formData.items.map((form) => form.slug));
      const localForms = getPersonalForms(ownerId);
      let importedAny = false;
      for (const localForm of localForms) {
        const slug = `personal-${ownerId}-${localForm.id}`.toLowerCase().replace(/[^a-z0-9-]+/g, "-");
        if (existingSlugs.has(slug)) continue;
        try {
          await apiPost("/admin/forms", {
            name: localForm.name,
            description: localForm.description || "",
            content_json: localForm.content_json,
            is_active: true,
            slug,
          });
          existingSlugs.add(slug);
          importedAny = true;
        } catch (err) {
          console.warn(`Could not import personal form '${localForm.name}' into the flow composer.`, err);
        }
      }
      if (importedAny) formData = await apiGet<{ items: FormItem[] }>("/admin/forms");
    }

    setDetail(data);
    setName(data.name);
    setDescription(data.description || "");
    setContentJson(data.content_json || "");
    if (data.model_configuration) {
      setModelProvider(data.model_configuration.provider || "openai");
      setModelName(data.model_configuration.name || "gpt-4o-mini");
      setModelTemp(data.model_configuration.temperature ?? 0.7);
    }
    setIsActive(data.is_active);
    setForms(formData.items);
  }

  useEffect(() => {
    let active = true;
    authService.getMe().then((user) => {
      if (!active) return;
      setCurrentUserId(user.id);
      setIsAdmin(user.role === "admin" || user.role === "superadmin");
      return loadDetail(user.id);
    }).catch((err: Error) => {
      if (active) toast.error(err.message || "Failed to load flow contents");
    });
    return () => { active = false; };
  }, [id]);

  async function handleSave() {
    setSaving(true);
    try {
      await apiPut(`/admin/flows/${id}`, {
        name,
        description,
        content_json: contentJson,
        model_configuration: {
          provider: modelProvider,
          name: modelName,
          temperature: modelTemp,
        },
        is_active: isActive,
      });
      toast.success("Flow updated");
      logActivity("updated flow", name);
      await loadDetail();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to save");
    } finally {
      setSaving(false);
    }
  }

  async function handleAddStep() {
    if (!stepFormId || !detail) return;
    try {
      await apiPost(`/admin/flows/${id}/steps`, {
        form_id: stepFormId,
        step_number: (detail.steps?.length || 0) + 1,
        is_required: stepRequired,
      });
      setStepFormId("");
      toast.success("Step added");
      logActivity("added form to flow", `${detail.name} - ${stepFormId}`);
      await loadDetail();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to add step");
    }
  }

  async function handleRemoveStep(formId: string) {
    try {
      await apiDelete(`/admin/flows/${id}/steps/${formId}`);
      toast.success("Step removed");
      logActivity("removed form from flow", `${detail?.name || "Flow"} - ${formId}`);
      await loadDetail();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to remove step");
    }
  }

  async function handleUpload(file: File | null) {
    if (!file) return;
    const text = await file.text();
    setNewFormJson(text);
  }

  async function handleCreateForm() {
    setCreatingForm(true);
    try {
      const payload = {
        name: newFormName,
        description: newFormDesc,
        content_json: newFormJson,
        is_active: newFormActive,
      };
      const data = await apiPost<{ item: FormItem }>("/admin/forms", payload);
      logActivity("created form", payload.name);
      await loadDetail();
      setStepFormId(data.item.id);
      setModalOpen(false);
      setNewFormName("");
      setNewFormDesc("");
      toast.success("Form created and selected");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to create form");
    } finally {
      setCreatingForm(false);
    }
  }

  const handleDragStart = (e: React.DragEvent, index: number) => {
    setDraggedIndex(index);
    e.dataTransfer.effectAllowed = "move";
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
  };

  const handleDrop = async (e: React.DragEvent, dropIndex: number) => {
    e.preventDefault();
    if (draggedIndex === null || draggedIndex === dropIndex || !detail) {
      setDraggedIndex(null);
      return;
    }
    const newSteps = [...detail.steps];
    const [moved] = newSteps.splice(draggedIndex, 1);
    newSteps.splice(dropIndex, 0, moved);
    setDetail({ ...detail, steps: newSteps });
    setDraggedIndex(null);
    try {
      await apiPut(`/admin/flows/${id}/steps/reorder`, {
        steps: newSteps.map((s) => ({ form_id: s.form_id, is_required: s.is_required })),
      });
      toast.success("Steps reordered");
      logActivity("reordered flow steps", detail.name);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to reorder");
      await loadDetail();
    }
  };

  return (
    <AppShell>
      <div className="w-full">
        <div className="mb-6">
          <Button
            variant="ghost"
            onClick={() => void navigate(isAdmin ? "/admin/flows" : "/flows")}
            className="gap-2 -ml-3 text-muted-foreground hover:text-foreground"
          >
            <ArrowLeft className="h-4 w-4" /> Back to flows
          </Button>
        </div>

        <PageHeader
          title={
            <div className="flex items-center gap-2 flex-wrap">
              <span>{name || "Edit Flow"}</span>
              {detail?.scope === "personal" || detail?.created_by_user_id ? (
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-blue-500/10 text-blue-700 dark:text-blue-300 border border-blue-500/20">
                  Personal Flow
                </span>
              ) : detail?.scope === "organization" || detail?.organization_id ? (
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-primary/10 text-primary border border-primary/20">
                  Organization Flow
                </span>
              ) : (
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-muted text-muted-foreground border border-border">
                  Global Flow
                </span>
              )}
            </div>
          }
          description="Manage flow metadata and arrange reusable forms into ordered steps."
        />

        <div className="grid gap-8 lg:grid-cols-[1fr_1.5fr] items-start">
          <Card className="p-4 sm:p-6 flex flex-col lg:sticky lg:top-4 min-h-[calc(100vh-14rem)] h-auto lg:h-[calc(100vh-14rem)]">
            <div className="flex items-center gap-2 text-sm font-medium shrink-0 mb-4">
              <Database className="h-4 w-4" />
              Flow metadata
            </div>
            <div className="grid gap-4 overflow-y-auto flex-1 pr-2 pb-4">
              <div className="space-y-2">
                <label className="text-xs font-medium text-foreground/80">Name</label>
                <Input value={name} onChange={(e) => setName(e.target.value)} />
              </div>
              <div className="space-y-2">
                <label className="text-xs font-medium text-foreground/80">Description</label>
                <Input value={description} onChange={(e) => setDescription(e.target.value)} />
              </div>
              <div className="space-y-2">
                <label className="text-xs font-medium text-foreground/80">Default Flow Model</label>
                <div className="grid grid-cols-2 gap-2">
                  <Input
                    placeholder="Provider (e.g. openai)"
                    value={modelProvider}
                    onChange={(e) => setModelProvider(e.target.value)}
                  />
                  <Input
                    placeholder="Model Name (e.g. gpt-4o)"
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                  />
                </div>
                <div className="flex items-center gap-2 pt-1">
                  <span className="text-xs text-muted-foreground shrink-0">Temperature ({modelTemp}):</span>
                  <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.1"
                    value={modelTemp}
                    onChange={(e) => setModelTemp(parseFloat(e.target.value))}
                    className="w-full accent-primary"
                  />
                </div>
              </div>
              <div className="space-y-2">
                <label className="text-xs font-medium text-foreground/80">Flow JSON</label>
                <Textarea
                  value={contentJson}
                  onChange={(e) => setContentJson(e.target.value)}
                  rows={12}
                  className="font-mono text-sm"
                />
              </div>
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  checked={isActive}
                  onChange={(e) => setIsActive(e.target.checked)}
                />
                Active
              </label>
            </div>
            <div className="flex gap-2 shrink-0 pt-4 border-t border-border mt-auto">
              <Button onClick={() => void handleSave()} disabled={saving}>
                {saving ? "Saving..." : "Update flow"}
              </Button>
            </div>
          </Card>

          <Card className="p-6 space-y-4">
            <div className="text-sm font-medium">Flow steps</div>
            <div className="rounded-lg border border-border p-4 space-y-3 bg-muted/20">
              <div className="grid gap-3 md:grid-cols-[1fr_140px]">
                <div className="space-y-2">
                  <label className="text-xs font-medium text-foreground/80">Form</label>
                  <div className="flex gap-2 ">
                    <select
                      className="h-10 w-full rounded-md border border-input bg-background px-3 text-sm focus:outline-none focus:ring-2 focus:ring-primary"
                      value={stepFormId}
                      onChange={(e) => setStepFormId(e.target.value)}
                    >
                      <option value="">Select a form</option>
                      {forms.map((f) => (
                        <option key={f.id} value={f.id}>{f.name}</option>
                      ))}
                    </select>
                    {(isAdmin || detail?.scope === "personal") && (
                      <Button variant="secondary" className="px-3 shrink-0" onClick={() => setModalOpen(true)}>
                        <Plus className="h-4 w-4 mr-1" /> New Form
                      </Button>
                    )}
                  </div>
                </div>
                <div className="flex items-end">
                  <label className="flex h-10 items-center gap-2 text-sm">
                    <input
                      type="checkbox"
                      checked={stepRequired}
                      onChange={(e) => setStepRequired(e.target.checked)}
                      className="h-4 w-4"
                    />
                    Required
                  </label>
                </div>
              </div>
              <Button onClick={() => void handleAddStep()} disabled={!stepFormId} variant="primary">
                <Plus className="h-4 w-4 mr-2" /> Add to Flow
              </Button>
            </div>

            <div className="overflow-hidden rounded-lg border border-border">
              <table className="min-w-full divide-y divide-border text-sm">
                <thead className="bg-muted/40">
                  <tr>
                    <th className="px-3 py-3 w-10"></th>
                    <th className="px-3 py-3 text-left font-medium text-muted-foreground">Form</th>
                    <th className="px-3 py-3 text-left font-medium text-muted-foreground">Required</th>
                    <th className="px-3 py-3 text-left font-medium text-muted-foreground">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border bg-background">
                  {detail?.steps?.length ? (
                    detail.steps.map((step, index) => (
                      <tr
                        key={step.form_id}
                        draggable
                        onDragStart={(e) => handleDragStart(e, index)}
                        onDragOver={handleDragOver}
                        onDrop={(e) => void handleDrop(e, index)}
                        onDragEnd={() => setDraggedIndex(null)}
                        className={`hover:bg-muted/30 transition-colors ${draggedIndex === index ? "opacity-50 bg-muted" : ""}`}
                      >
                        <td className="px-3 py-2 cursor-grab active:cursor-grabbing">
                          <GripVertical className="h-4 w-4 text-muted-foreground/50" />
                        </td>
                        <td className="px-3 py-2 font-medium">{step.form_name || step.form_slug || step.form_id}</td>
                        <td className="px-3 py-2">{step.is_required ? "Yes" : "No"}</td>
                        <td className="px-3 py-2">
                          <div className="flex items-center gap-1">
                            {(isAdmin || step.form_created_by_user_id === currentUserId) && (
                              <Button
                                variant="ghost"
                                size="sm"
                                onClick={() => void navigate(`/admin/forms/${step.form_id}`)}
                              >
                                <Edit className="h-3.5 w-3.5" />
                              </Button>
                            )}
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => void handleRemoveStep(step.form_id)}
                              className="text-red-500 hover:bg-red-50"
                            >
                              <Trash2 className="h-4 w-4" />
                            </Button>
                          </div>
                        </td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td className="px-3 py-8 text-muted-foreground text-center" colSpan={4}>
                        No steps assigned yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </div>
      {/* Create Form Modal */}
      <Dialog open={modalOpen} onOpenChange={setModalOpen}>
        <DialogContent className="w-[95vw] max-w-6xl max-h-[92vh] flex flex-col">
          <DialogHeader>
            <DialogTitle>New form</DialogTitle>
            <DialogDescription>
              Configure input fields, prompt instructions, and model settings to create a new reusable form.
            </DialogDescription>
          </DialogHeader>

          <div className="grid gap-4 mt-2 overflow-y-auto pr-1 flex-1">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-foreground/80">Name</label>
                <Input
                  value={newFormName}
                  onChange={(e) => setNewFormName(e.target.value)}
                  placeholder="My Form"
                />
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-medium text-foreground/80">Description</label>
                <Input
                  value={newFormDesc}
                  onChange={(e) => setNewFormDesc(e.target.value)}
                  placeholder="Optional description"
                />
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-border pt-2">
              <span className="text-xs font-semibold text-foreground">Form Configuration</span>
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-muted-foreground hover:text-foreground">
                <Upload className="h-3.5 w-3.5" />
                Upload JSON
                <input
                  type="file"
                  accept=".json,application/json"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0] ?? null;
                    void handleUpload(file);
                  }}
                />
              </label>
            </div>

            <FormBuilder
              contentJson={newFormJson}
              onChangeContentJson={setNewFormJson}
              formName={newFormName}
              onFormNameChange={setNewFormName}
              formDescription={newFormDesc}
              onFormDescriptionChange={setNewFormDesc}
            />

            <label className="flex items-center gap-2 text-sm text-foreground pt-2">
              <input
                type="checkbox"
                checked={newFormActive}
                onChange={(e) => setNewFormActive(e.target.checked)}
                className="h-4 w-4 rounded border-border text-primary"
              />
              Active
            </label>
          </div>

          <div className="flex gap-2 pt-4 border-t border-border mt-2">
            <Button onClick={() => void handleCreateForm()} disabled={creatingForm || !newFormName.trim()}>
              {creatingForm ? "Creating..." : "Create form"}
            </Button>
            <Button variant="secondary" onClick={() => setModalOpen(false)} disabled={creatingForm}>
              Cancel
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </AppShell>
  );
}

