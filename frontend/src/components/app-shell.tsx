import { Link, useLocation, useNavigate } from "react-router-dom";
import {
  LayoutDashboard,
  Workflow,
  Users,
  Building2,
  Settings,
  ListTree,
  ShieldCheck,
  Form,
  Sparkles,
  BookmarkCheck,
  Cpu,
} from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { authService } from "@/lib/auth";
import { apiGet } from "@/lib/api";
import { clearRecentActivity } from "@/lib/activity";
import { Button } from "@/components/ui-kit";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarSeparator,
  SidebarTrigger,
  SidebarUserFooter,
} from "@/components/ui/sidebar";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Toaster } from "sonner";

type NavItem = {
  title: string;
  url: string;
  icon: typeof LayoutDashboard;
  roles: Array<"admin" | "user" | "member" | "superadmin">;
  group?: "main" | "user";
};

const ALL_ITEMS: NavItem[] = [
  { title: "Dashboard", url: "/dashboard", icon: LayoutDashboard, roles: ["admin", "user", "superadmin", "member"] },
  { title: "Organization", url: "/organization", icon: Building2, roles: ["admin"] },
  { title: "Organizations", url: "/admin/organizations", icon: Building2, roles: ["superadmin"] },
  { title: "Users", url: "/users", icon: Users, roles: ["admin", "superadmin"] },
  { title: "Flows", url: "/flows", icon: Workflow, roles: ["admin", "member", "user", "superadmin"] },
  { title: "Forms", url: "/forms", icon: Form, roles: ["admin", "member", "user"] },
  { title: "Forms", url: "/admin/forms", icon: Form, roles: ["superadmin"] },
  { title: "AI Models", url: "/models", icon: Cpu, roles: ["admin", "member", "user"] },
  { title: "AI Models", url: "/admin/models", icon: Cpu, roles: ["superadmin"] },
  // { title: "Flow Access", url: "/admin/manage-flows", icon: ShieldCheck, roles: ["superadmin"] },

  // User-specific options
  { title: "Saved Results", url: "/saved-results", icon: BookmarkCheck, roles: ["admin", "user", "superadmin", "member"], group: "user" },
  { title: "Settings", url: "/settings", icon: Settings, roles: ["admin", "user", "member", "superadmin"], group: "user" },
];

const ROUTE_PERMISSIONS: Array<{ prefix: string; roles: Array<"admin" | "user" | "member" | "superadmin"> }> = [
  // Members can open the composer for personal flows they own; the API enforces ownership.
  { prefix: "/admin/flows", roles: ["admin", "member", "user", "superadmin"] },
  { prefix: "/admin/forms", roles: ["admin", "superadmin"] },
  { prefix: "/admin", roles: ["superadmin"] },
  { prefix: "/organization", roles: ["admin"] },
  { prefix: "/users", roles: ["admin", "superadmin"] },
  { prefix: "/flows", roles: ["admin", "member", "user", "superadmin"] },
  { prefix: "/forms", roles: ["admin", "member", "user", "superadmin"] },
  { prefix: "/models", roles: ["admin", "member", "user", "superadmin"] },
  { prefix: "/saved-results", roles: ["admin", "user", "superadmin", "member"] },
  { prefix: "/settings", roles: ["admin", "user", "member", "superadmin"] },
  { prefix: "/dashboard", roles: ["admin", "user", "superadmin", "member"] },
];

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = useLocation().pathname;
  const navigate = useNavigate();
  const [role, setRole] = useState<"admin" | "user" | "member" | "superadmin" | null>(null);
  const [name, setName] = useState<string | null>(null);
  const [buildSha, setBuildSha] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [logoutOpen, setLogoutOpen] = useState(false);

  const mainItems = useMemo(
    () => ALL_ITEMS.filter((item) => (!role || item.roles.includes(role)) && item.group !== "user"),
    [role],
  );

  const userItems = useMemo(
    () => ALL_ITEMS.filter((item) => (!role || item.roles.includes(role)) && item.group === "user"),
    [role],
  );

  useEffect(() => {
    let active = true;
    authService
      .getMe()
      .then((user) => {
        if (!active) return;
        setRole((user.role as "admin" | "user" | "member" | "superadmin" | null) ?? null);
        setName(user.name || null);
      })
      .catch(() => {
        if (!active) return;
        setRole(null);
        setName(null);
        authService.clearSession();
        const currentPath = pathname + window.location.search;
        const redirectParam =
          currentPath && currentPath !== "/" && currentPath !== "/login"
            ? `?redirect=${encodeURIComponent(currentPath)}`
            : "";
        navigate(`/login${redirectParam}`, { replace: true });
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    apiGet<{ git_sha?: string | null; version?: string | null }>("/version")
      .then((version) => {
        if (!active) return;
        setBuildSha(version.git_sha || version.version || null);
      })
      .catch(() => {
        if (active) setBuildSha(null);
      });

    return () => {
      active = false;
    };
  }, [navigate]);

  useEffect(() => {
    if (!role) return;
    const matched = ROUTE_PERMISSIONS.find(
        (item) => pathname === item.prefix || pathname.startsWith(item.prefix + "/"),
      );
    if (matched && !matched.roles.includes(role)) {
      navigate("/dashboard");
    }
  }, [navigate, pathname, role]);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-background text-foreground">
        <div className="text-sm text-muted-foreground">Loading workspace...</div>
      </div>
    );
  }

  return (
    <SidebarProvider defaultOpen>
      <Toaster position="top-center" richColors />
      <div className="flex min-h-svh w-full bg-background text-foreground">
        <Sidebar collapsible="icon">
          <SidebarHeader className="border-b border-sidebar-border px-4 py-4">
            <Link to="/" className="flex items-center gap-2 font-semibold tracking-tight">
              <Sparkles className="h-4 w-4" strokeWidth={2.25} />
              <span>PromptFlow</span>
            </Link>
          </SidebarHeader>

          <SidebarContent>
            <SidebarGroup>
              <SidebarGroupLabel>Workspace</SidebarGroupLabel>
              <SidebarMenu>
                {mainItems.map((item) => {
                  const active =
                    pathname === item.url ||
                    pathname.startsWith(item.url + "/") ||
                    (item.url === "/admin/forms" && pathname.startsWith("/forms")) ||
                    (item.url === "/admin/models" && pathname.startsWith("/models"));
                  return (
                    <SidebarMenuItem key={item.url}>
                      <SidebarMenuButton asChild isActive={active}>
                        <Link to={item.url}>
                          <item.icon className="h-4 w-4" />
                          <span>{item.title}</span>
                        </Link>
                      </SidebarMenuButton>
                    </SidebarMenuItem>
                  );
                })}
              </SidebarMenu>
            </SidebarGroup>

            {userItems.length > 0 && (
              <>
                <SidebarSeparator className="my-2" />
                <SidebarGroup>
                  <SidebarMenu>
                    {userItems.map((item) => {
                      const active = pathname === item.url || pathname.startsWith(item.url + "/");
                      return (
                        <SidebarMenuItem key={item.url}>
                          <SidebarMenuButton asChild isActive={active}>
                            <Link to={item.url}>
                              <item.icon className="h-4 w-4" />
                              <span>{item.title}</span>
                            </Link>
                          </SidebarMenuButton>
                        </SidebarMenuItem>
                      );
                    })}
                  </SidebarMenu>
                </SidebarGroup>
              </>
            )}
          </SidebarContent>

          <SidebarFooter className="mt-auto p-2">
            <SidebarUserFooter
              name={name || "User"}
              role={role}
              buildSha={buildSha}
              onClick={() => setLogoutOpen(true)}
            />
          </SidebarFooter>
        </Sidebar>

        <SidebarInset>
          <div className="sticky top-0 z-20 flex h-14 items-center gap-3 border-b border-border bg-background/95 px-4 backdrop-blur md:hidden">
            <SidebarTrigger />
            <Link to="/" className="flex items-center gap-2 font-semibold shrink-0">
              <Sparkles className="h-4 w-4" />
              PromptFlow
            </Link>
          </div>
          <main className="min-w-0 px-4 py-5 sm:px-6 sm:py-8 md:px-10 md:py-10">
            {children}
          </main>
        </SidebarInset>
      </div>

      <Dialog open={logoutOpen} onOpenChange={setLogoutOpen}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>Log out?</DialogTitle>
            <DialogDescription>You'll need to Login again to keep using PromptFlow.</DialogDescription>
          </DialogHeader>
          <DialogFooter className="mt-4">
            <Button variant="secondary" onClick={() => setLogoutOpen(false)}>
              Cancel
            </Button>
            <Button
              onClick={() =>
                void authService.logout().then(() => {
                  clearRecentActivity();
                  setLogoutOpen(false);
                  navigate("/login");
                })
              }
            >
              Log out
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </SidebarProvider>
  );
}

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: ReactNode;
  description?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-col items-start justify-between gap-3 sm:flex-row sm:gap-4">
      <div className="min-w-0">
        <h1 className="text-2xl font-semibold tracking-tight md:text-3xl">{title}</h1>
        {description && <p className="mt-1.5 text-sm text-muted-foreground">{description}</p>}
      </div>
      {actions && <div className="flex w-full flex-wrap gap-2 sm:w-auto sm:shrink-0">{actions}</div>}
    </div>
  );
}
