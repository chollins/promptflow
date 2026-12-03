import { Link, useNavigate, useParams } from "react-router-dom";
import { useEffect, useState } from "react";
import { ArrowLeft, Database, Play, Trash2 } from "lucide-react";
import { AppShell, PageHeader } from "@/components/app-shell";
import { Button, Card, Input } from "@/components/ui-kit";
import { Textarea } from "@/components/ui/textarea";
import { apiDelete, apiGet, apiPut } from "@/lib/api";
import { logActivity } from "@/lib/activity";
import { toast } from "sonner";
import { FormBuilder } from "@/components/FormBuilder";

type FormDetail = {
  id: string;
  name: string;
  slug: string;
  description: string | null;
  content_json: string | null;
  is_active: boolean;
  scope?: "organization" | "global" | "personal";
  organization_id?: string | null;
  created_by_user_id?: string | null;
};

export default function FormDetailView() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [form, setForm] = useState<FormDetail | null>(null);
  const [isAdmin, setIsAdmin] = useState(false);

  useEffect(() => {
    let active = true;
    apiGet<{ role?: string | null }>("/auth/me")
      .then((user) => active && setIsAdmin(user.role === "admin" || user.role === "superadmin"))
      .catch(() => {});
    setLoading(true);
    apiGet<FormDetail>(`/admin/forms/${id}`)
      .then((data) => {
        if (active) setForm(data);
        if (active) logActivity("viewed form", data.name);
      })
      .catch((err: Error) => {
        if (active) toast.error(err.message || "Failed to load form");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [id]);

  async function handleSave() {
    if (!form) return;
    setSaving(true);
    try {
      const payload = {
        name: form.name,
        description: form.description,
        content_json: form.content_json,
        is_active: form.is_active,
      };
      await apiPut(`/admin/forms/${form.id}`, payload);
      toast.success("Form saved successfully");
      logActivity("updated form", form.name);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to save form");
    } finally {
      setSaving(false);
    }
  }

  async function handleDelete() {
    if (!form) return;
    if (!window.confirm("Delete this form?")) return;
    try {
      await apiDelete(`/admin/forms/${form.id}`);
      toast.success("Form deleted");
      logActivity("deleted form", form.name);
      void navigate("/admin/forms");
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to delete form");
    }
  }

  if (loading) {
    return (
      <AppShell>
        <div className="w-full p-8 text-center text-muted-foreground">
          Loading form details...
        </div>
      </AppShell>
    );
  }

  if (!form) {
    return (
      <AppShell>
        <div className="w-full p-8 text-center">
          <div className="text-destructive mb-4">Form not found.</div>
          <Button asChild variant="outline">
            <Link to="/admin/forms">Back to Forms</Link>
          </Button>
        </div>
      </AppShell>
    );
  }

  return (
    <AppShell>
      <div className="w-full">
        <div className="mb-6">
          <Button variant="ghost" onClick={() => window.history.back()} className="gap-2 -ml-3 text-muted-foreground hover:text-foreground">
            <ArrowLeft className="h-4 w-4" /> Back
          </Button>
        </div>
        <PageHeader
          title={
            <div className="flex items-center gap-2 flex-wrap">
              <span>{form.name || "Edit Form"}</span>
              {form.scope === "personal" || form.created_by_user_id ? (
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-blue-500/10 text-blue-700 dark:text-blue-300 border border-blue-500/20">
                  Personal Form
                </span>
              ) : form.scope === "organization" || form.organization_id ? (
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-primary/10 text-primary border border-primary/20">
                  Organization Form
                </span>
              ) : (
                <span className="text-xs px-2.5 py-0.5 rounded-full font-medium bg-muted text-muted-foreground border border-border">
                  Global Form
                </span>
              )}
            </div>
          }
          description={form.slug || "Manage form properties and JSON schema."}
          actions={
            <div className="flex items-center gap-2 flex-wrap">
              <Button
                variant="outline"
                className="gap-2 text-foreground hover:bg-muted"
                onClick={() => void navigate(`/forms/${form.id}`)}
              >
                <Play className="h-4 w-4 fill-current" /> Run Form
              </Button>
              {isAdmin && (
                <Button variant="outline" className="text-red-500 hover:text-red-600 hover:bg-red-50 gap-2" onClick={handleDelete}>
                  <Trash2 className="h-4 w-4" /> Delete Form
                </Button>
              )}
            </div>
          }
        />

        <Card className="p-4 sm:p-6 flex flex-col min-h-[calc(100vh-14rem)] h-auto lg:h-[calc(100vh-14rem)]">
          <div className="flex items-center gap-2 text-sm font-medium shrink-0 mb-4">
            <Database className="h-4 w-4" />
            Form Details
          </div>

          <div className="grid gap-6 overflow-y-auto flex-1 pr-2 pb-4">
            <div className="space-y-2">
              <label className="text-sm font-medium text-foreground/80">Name</label>
              <Input
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                className="max-w-md"
              />
            </div>

            <div className="space-y-2">
              <label className="text-sm font-medium text-foreground/80">Description</label>
              <Input
                value={form.description || ""}
                onChange={(e) => setForm({ ...form, description: e.target.value })}
              />
            </div>

            <div className="space-y-2 flex-1 flex flex-col border-t border-border pt-4">
              <FormBuilder
                contentJson={form.content_json || ""}
                onChangeContentJson={(json) => setForm({ ...form, content_json: json })}
                formName={form.name}
                onFormNameChange={(name) => setForm({ ...form, name })}
                formDescription={form.description || ""}
                onFormDescriptionChange={(desc) => setForm({ ...form, description: desc })}
              />
            </div>

            <label className="flex items-center gap-2 text-sm text-foreground">
              <input
                type="checkbox"
                checked={form.is_active}
                onChange={(e) => setForm({ ...form, is_active: e.target.checked })}
                className="h-4 w-4 rounded border-input focus:ring-primary"
              />
              Active
            </label>
          </div>

          <div className="flex gap-2 pt-4 border-t border-border">
            <Button className="px-3 py-2" onClick={() => void handleSave()} disabled={saving} size="md">
              {saving ? "Saving..." : "Save Changes"}
            </Button>
          </div>
        </Card>
      </div>
    </AppShell>
  );
}

