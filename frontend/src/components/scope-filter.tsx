type Scope = "all" | "global" | "organization" | "personal";

export function matchesScope(item: { scope?: "organization" | "global" | "personal"; organization_id?: string | null; created_by_user_id?: string | null }, scope: Scope) {
  if (scope === "all") return true;
  const isPersonal = item.scope === "personal" || Boolean(item.created_by_user_id);
  const isOrganization = item.scope === "organization" || Boolean(item.organization_id);
  if (scope === "personal") return isPersonal;
  if (isPersonal) return false;
  return scope === "organization" ? isOrganization : !isOrganization;
}

export function ScopeFilter({ value, onChange, includePersonal = false }: { value: Scope; onChange: (scope: Scope) => void; includePersonal?: boolean }) {
  return (
    <label className="flex shrink-0 items-center gap-2 text-xs font-medium text-muted-foreground">
      Scope
      <select
        aria-label="Filter by scope"
        value={value}
        onChange={(event) => onChange(event.target.value as Scope)}
        className="h-9 min-w-36 rounded-md border border-border bg-background px-3 text-sm font-normal text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <option value="all">All</option>
        <option value="global">Global</option>
        <option value="organization">Organization</option>
        {includePersonal && <option value="personal">My flows</option>}
      </select>
    </label>
  );
}
