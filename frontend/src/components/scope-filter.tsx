type Scope = "all" | "global" | "organization";

export function matchesScope(item: { scope?: "organization" | "global"; organization_id?: string | null }, scope: Scope) {
  if (scope === "all") return true;
  const isOrganization = item.scope === "organization" || Boolean(item.organization_id);
  return scope === "organization" ? isOrganization : !isOrganization;
}

export function ScopeFilter({ value, onChange }: { value: Scope; onChange: (scope: Scope) => void }) {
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
      </select>
    </label>
  );
}
