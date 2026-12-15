# Single Sign-On Implementation Plan

## Goal

Let a customer sign in once and open PromptFlow, 7MA, Prospect Research, and future Digital Mixology products without maintaining a separate password for each one. Keep the marketing site and product applications independently deployable.

## Recommendation

Use a managed OpenID Connect (OIDC) identity provider as the shared identity service. DigitalMixology.com remains the marketing site. Each hosted product remains its own application and backend, registered as an OIDC client with the identity provider. The identity provider authenticates the person; each product independently decides what that person is allowed to do.

```mermaid
flowchart LR
    U[Customer browser] --> M[Digital Mixology marketing site]
    U --> P[PromptFlow]
    U --> A[7MA]
    U --> R[Prospect Research]
    P -->|OIDC redirect and callback| I[Shared identity provider]
    A -->|OIDC redirect and callback| I
    R -->|OIDC redirect and callback| I
    M -->|Optional OIDC sign-in| I
    P --> PD[(PromptFlow data and permissions)]
    A --> AD[(7MA data and permissions)]
    R --> RD[(Prospect Research data and permissions)]
```

Use Authorization Code flow with PKCE for browser sign-in. Product backends should validate tokens and establish their own secure application sessions. The frontend should not store access or refresh tokens in local storage. Prefer the provider's supported backend web-app flow and secure, HTTP-only, `Secure`, appropriately `SameSite` cookies for each product session.

Do not merge product databases or give one product direct access to another product's database as part of SSO. Authentication is shared; user profiles, tenant membership, product entitlements, roles, and data boundaries remain product-owned.

## Identity and account model

- The identity provider is the source of truth for authentication and the stable user identity. Use the OIDC `iss` (issuer) and `sub` (subject) pair as the external identity key; do not use email as the permanent key because email can change.
- Each product maintains a local user/profile record linked to that external identity. Provision or update it on first successful sign-in (just-in-time provisioning) or through a controlled provisioning process.
- Keep organization/tenant membership and roles in each product initially. A user may be an admin in one product, a viewer in another, and have no entitlement to a third.
- Define how existing accounts are linked before launch. Match-and-link by verified email only under a documented migration policy; handle duplicate emails, unverified addresses, and accounts with conflicting organizations explicitly. Never silently merge accounts solely on an unverified email claim.
- Decide whether a shared customer directory is needed later. If so, centralize identity and basic profile data first; move product permissions only when there is a clear cross-product administration need.

## Sign-in experience

1. Add a clear **Log in** entry on DigitalMixology.com. It can link directly to a product, or launch a central account page if users need to choose a product.
2. Product login buttons redirect to the identity provider with the product's registered client ID, exact callback URL, state, nonce, and PKCE parameters.
3. The provider authenticates the customer and returns the browser to that product's registered callback.
4. The backend validates the authorization response, issuer, audience/client, signature, state, nonce, expiry, and PKCE exchange; it then creates or updates the local product user and opens that product's session.
5. If the customer already has a provider session, the provider can return them without asking for credentials again. Each product still performs its own entitlement and authorization checks.
6. Logout clears the local product session. Decide whether the user-facing **Log out** should also end the identity-provider session and other product sessions (global logout); implement provider-supported OIDC logout and post-logout redirects only after testing the chosen provider's behavior.

The marketing site does not need to handle credentials or tokens just to link customers into PromptFlow. A shared login button can point to PromptFlow, which starts the OIDC flow. Add marketing-site OIDC integration only if the site needs personalized account pages or a central product launcher.

## Product integration scope

### PromptFlow

- Add OIDC login and callback handling to the Flask backend and replace password authentication for newly migrated accounts.
- Map the external `(issuer, subject)` identity to the existing `User` record. Keep PromptFlow's `organization_id`, role, flow access, and model permissions product-local.
- Preserve the invitation flow: an invitation can provision or attach a PromptFlow membership after identity sign-in, but it must not grant access based only on a browser-supplied email.
- Adapt the existing login and logout routes, session validation, password reset, user creation, and organization onboarding. Decide whether local passwords remain as a temporary fallback and set an end date for removing them.
- Review cross-site cookie and CORS behavior based on the actual production domains. Prefer same-site deployment domains where practical; configure exact trusted origins and callback URLs rather than wildcard origins.

### 7MA and Prospect Research

- Register each application independently with the identity provider, using distinct client IDs, secrets, callback URLs, scopes, and logout URLs.
- Integrate each product with the provider's supported OIDC library. Do not share client secrets or product session cookies between applications.
- Keep product-specific role and data authorization in that product's backend.

## Security requirements

- Use a maintained OIDC client/library for each backend; do not implement JWT validation, authorization-code exchange, or cryptography manually.
- Enforce HTTPS in production. Store client secrets in the hosting platform's secret manager/environment configuration; never commit them or send them to browser code.
- Register exact redirect and logout URLs. Validate `state`, `nonce`, PKCE, issuer, audience, signature, token expiry, and allowed algorithms.
- Use short-lived access tokens and secure server-side sessions. Avoid long-lived browser tokens and local storage. Rotate secrets and document a recovery procedure.
- Keep authorization checks in every product API. A valid identity token proves who signed in; it does not grant a product role or tenant access.
- Add rate limits and abuse controls to sign-in, account linking, invitation acceptance, and recovery flows. Rely on the identity provider for password policy, MFA, and credential recovery where feasible.
- Avoid leaking whether an email exists in public account flows. Log authentication events without logging passwords, authorization codes, client secrets, or raw tokens.
- Define account suspension and deletion behavior. Deactivating a central identity should block new product sessions; product data retention/deletion remains governed per product.

## Delivery phases

### Phase 0 — Confirm the deployment and account inventory

- Record the production URL, framework, hosting provider, current authentication method, and callback constraints for PromptFlow, 7MA, and Prospect Research.
- Inventory existing users, duplicate emails, organization memberships, invitation paths, password-reset flows, and service accounts.
- Select an identity provider that supports OIDC, MFA, account recovery, application clients, and the required user lifecycle. Compare operational ownership, pricing, data region, and migration/export options.
- Decide account linking, local-password transition, global logout expectations, and who administers customer access.

**Exit criteria:** approved provider, authoritative domain list, account-linking rules, and product-by-product entitlement owner.

### Phase 1 — Configure the identity foundation

- Set up the production tenant/realm and separate development/staging environments.
- Configure branded sign-in, verified email, MFA policy, recovery, session lifetime, and administrative access controls.
- Register one confidential OIDC client per product/backend; configure exact callback and logout URLs, scopes, and secrets.
- Document client IDs, secret rotation, issuer URLs, environment variables, and emergency access procedures.

**Exit criteria:** a staging user can authenticate through each client, and invalid callback/origin values are rejected.

### Phase 2 — Integrate PromptFlow in staging

- Add OIDC start, callback, and logout endpoints with a supported Flask OIDC client.
- Add an external-identity mapping to PromptFlow users. Use a migration that permits a user to have an external identity while preserving existing local account data.
- Implement safe first-login provisioning and an explicit process for linking existing users and invitation-based memberships.
- Keep all PromptFlow authorization checks and organization/flow ownership behavior in place after authentication changes.
- Add a login entry point and account-state error handling. Do not expose raw provider errors or token data in the UI.

**Exit criteria:** staging sign-in, sign-out, invitation acceptance, account linking, suspended-user denial, and role/organization isolation work with representative existing accounts.

### Phase 3 — Integrate the other products

- Add independent clients and OIDC integrations to 7MA and Prospect Research.
- Map identities to each product's local user records and preserve each product's authorization model.
- Add product-specific access-denied and account-provisioning flows so a valid login does not imply an entitlement.

**Exit criteria:** one provider login can open all products for which the user has entitlements; an unentitled product denies access.

### Phase 4 — Marketing site and customer navigation

- Add a prominent DigitalMixology.com **Log in** link to the chosen destination (PromptFlow or a product launcher).
- Add product links from the authenticated landing page only if users need a central launcher; protect each destination with its own sign-in and entitlement checks.
- Add return-to-product handling using an allowlist of approved destinations to prevent open redirects.

**Exit criteria:** visitors can reach the intended product from the business site, and sign-in returns them only to approved URLs.

### Phase 5 — Migrate and launch

- Pilot with internal users and a small customer group. Reconcile linked accounts and support tickets before broader rollout.
- Use a staged rollout: enable SSO for new accounts, then selected existing accounts, then the wider user base.
- Keep a time-limited fallback for users who cannot link accounts; monitor its use and communicate a retirement date.
- Publish customer instructions and internal support guidance for account linking, MFA, lost access, and product entitlement requests.
- After the agreed migration window, disable local password sign-in where appropriate, remove obsolete reset paths, and audit remaining local-only accounts.

**Exit criteria:** adoption and failure rates meet agreed targets, support can recover accounts, fallback usage is understood, and rollback remains available during the rollout window.

## Verification checklist

- Successful and failed OIDC callbacks; mismatched state, nonce, issuer, audience, signature, or PKCE are rejected.
- Existing account linking, changed email, duplicate email, unverified email, invitation acceptance, and first-time provisioning behave according to the approved rules.
- A user with no product entitlement cannot access that product's pages or API by guessing URLs or calling endpoints directly.
- Organization and tenant boundaries remain enforced; roles from one product do not grant roles in another.
- Session expiry, local logout, provider logout, MFA, and account suspension behave as documented.
- CORS, CSRF protection, cookie flags, callback origins, open-redirect protection, secret storage, and logs are reviewed in staging.
- Login and account recovery work on supported browsers and mobile layouts.
- Operational monitoring tracks callback errors, provisioning failures, account-link conflicts, and authentication outages without recording secrets.

## Decisions to make before implementation

1. Which identity provider will own customer identities, MFA, and password recovery?
2. What are the exact production URLs for PromptFlow, 7MA, Prospect Research, and DigitalMixology.com?
3. Should the DigitalMixology login link go straight to PromptFlow or to a product chooser?
4. Do the products share an existing customer account directory, and how should existing duplicate accounts be reconciled?
5. Should PromptFlow retain local-password login during a migration period? If so, what is the retirement date?
6. Should users be provisioned into a product automatically after SSO, or must an administrator/invitation grant product access?
7. Is signing out of one product expected to sign the user out of all products?
8. Who will administer identities, support account recovery, and respond to identity-provider outages?

## Suggested first release

Use the identity provider for authentication, integrate PromptFlow first, and leave each product's users, organizations, permissions, and data in its existing backend. Put a DigitalMixology.com login link to PromptFlow. Pilot account linking with a small group before adding the other products. This delivers single sign-on while keeping product access and data boundaries explicit.
