from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import uuid4

logger = logging.getLogger(__name__)

from flask import Blueprint, jsonify, request, session
from sqlalchemy import or_
from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db
from models import (
    Flow,
    FlowFormStep,
    Form,
    Invitation,
    Organization,
    OrganizationFlowAccess,
    Role,
    User,
    PasswordResetOTP,
    OrganizationModelLabel,
)
from services.flow_executor import execute_flow
from services.flow_service import (
    DuplicateFlowError,
    FlowNotFoundError,
    InvalidFlowError,
    create_flow,
    delete_flow,
    get_all_flows as list_all_flows,
    get_flow as load_flow,
    update_flow,
)
from services.email_service import send_invitation_email, send_password_reset_email
from services.form_executor import execute_form
from services.schemas.prompt_form import PromptForm
from services.form_service import (
    DuplicateFormError,
    FormNotFoundError,
    InvalidFormError,
    create_form,
    delete_form,
    find_form_by_id_or_slug,
    get_all_forms as list_all_forms,
    get_form as load_form,
    import_forms_from_markdown,
    update_form,
)
from services.markdown_prompt_parser import MarkdownPromptParseError
from services.diagnostics import diagnostic_policy_for
from services.saved_result_service import (
    save_execution_result,
    list_saved_results,
    get_saved_result_by_id,
    delete_saved_result,
    share_saved_result,
    unshare_saved_result,
    get_shared_result_by_token,
)
from services.model_registry import (
    get_available_models,
    get_model_categories,
    get_default_model,
    create_db_model,
    update_db_model,
    delete_db_model,
)
from services.organization_model_label_service import (
    get_organization_model_labels,
    get_organization_model_label_items,
    set_organization_model_label,
    delete_organization_model_label,
)
from flask import current_app

# Spec-mandated mapping from capability name → debug keys it controls.
# This is the second-pass allowlist: any debug key NOT in this map will
# never reach the client, regardless of what an executor accidentally populates.
_CAPABILITY_DEBUG_KEYS: dict[str, set[str]] = {
    "input_sources": {"input_sources"},
    "prompts": {"prompt_template", "resolved_prompt"},
    "model": {"model_configuration"},
    "output_schema": {"output_schema"},
    "raw_response": {"raw_response"},
    "execution": {"execution_details", "runtime_state"},
    # structured_output has no debug sub-key; it controls a frontend view
}

api = Blueprint("api", __name__)


@api.get("/api/models")
def list_available_models():
    current_user = _get_current_user()
    org_id = request.args.get("organization_id")
    if not org_id and current_user:
        org_id = current_user.organization_id

    # If org_id is not yet determined, check if a flow_id was passed
    if not org_id:
        flow_id = request.args.get("flow_id")
        if flow_id:
            flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
            if flow:
                access = OrganizationFlowAccess.query.filter_by(flow_id=flow.id).first()
                if access:
                    org_id = access.organization_id

    # Fallback to first organization with labels if org_id is not yet resolved
    if not org_id:
        first_label = OrganizationModelLabel.query.first()
        if first_label:
            org_id = first_label.organization_id

    category = request.args.get("category")
    models = get_available_models(category=category, organization_id=org_id)
    categories = get_model_categories()
    default_model = get_default_model()
    org_labels = get_organization_model_labels(org_id) if org_id else {}
    return jsonify({
        "models": models,
        "categories": categories,
        "default": default_model,
        "labels": org_labels,
        "organization_id": org_id,
        "count": len(models)
    })


@api.get("/api/admin/models")
def admin_list_models():
    _, error = _require_superadmin()
    if error:
        return error
    category = request.args.get("category")
    models = get_available_models(category=category, include_inactive=True)
    categories = get_model_categories()
    return jsonify({"models": models, "categories": categories, "count": len(models)})


@api.post("/api/admin/models")
def admin_create_model():
    _, error = _require_superadmin()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    try:
        m = create_db_model(payload)
        return jsonify({"ok": True, "id": m.model_id}), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to create model: {exc}"}), 400


@api.put("/api/admin/models/<model_id>")
def admin_update_model(model_id: str):
    _, error = _require_superadmin()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    try:
        m = update_db_model(model_id, payload)
        return jsonify({"ok": True, "id": m.model_id})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": f"Failed to update model: {exc}"}), 400


@api.delete("/api/admin/models/<model_id>")
def admin_delete_model(model_id: str):
    _, error = _require_superadmin()
    if error:
        return error
    try:
        delete_db_model(model_id)
        return jsonify({"ok": True})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": f"Failed to delete model: {exc}"}), 400


@api.get("/api/organization/model-labels")
def list_org_model_labels():
    """Get custom model labels for the user's organization.
    Both organization admins and members can view these labels."""
    current_user, error = _require_auth()
    if error:
        return error

    org_id = current_user.organization_id
    if not org_id:
        req_org_id = request.args.get("organization_id")
        if req_org_id:
            org_id = req_org_id
        else:
            first_label = OrganizationModelLabel.query.first()
            if first_label:
                org_id = first_label.organization_id

    if not org_id:
        return jsonify({"labels": {}, "items": []})

    labels_map = get_organization_model_labels(org_id)
    label_items = get_organization_model_label_items(org_id)
    return jsonify({
        "labels": labels_map,
        "items": label_items,
        "organization_id": org_id,
    })


@api.post("/api/organization/model-labels")
def set_org_model_label_route():
    """Set or update a model label/nickname for the admin's organization.
    Exclusive for organization admins ONLY."""
    current_user, error = _require_org_admin()
    if error:
        return error

    payload = request.get_json(silent=True) or {}
    model_id = payload.get("model_id") or payload.get("id")
    label = payload.get("label") or payload.get("nickname")

    if not model_id:
        return jsonify({"error": "Model ID is required."}), 400

    if not label or not str(label).strip():
        delete_organization_model_label(current_user.organization_id, model_id)
        return jsonify({"ok": True, "model_id": model_id, "label": None, "deleted": True})

    try:
        record = set_organization_model_label(current_user.organization_id, model_id, str(label))
        return jsonify({
            "ok": True,
            "id": record.id,
            "organization_id": record.organization_id,
            "model_id": record.model_id,
            "label": record.label,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Failed to set organization model label: %s", exc)
        return jsonify({"error": "Failed to set model label."}), 500


@api.put("/api/organization/model-labels/<model_id>")
def update_org_model_label_route(model_id: str):
    """Update a model label/nickname for the admin's organization.
    Exclusive for organization admins ONLY."""
    current_user, error = _require_org_admin()
    if error:
        return error

    payload = request.get_json(silent=True) or {}
    label = payload.get("label") or payload.get("nickname")

    if not label or not str(label).strip():
        delete_organization_model_label(current_user.organization_id, model_id)
        return jsonify({"ok": True, "model_id": model_id, "label": None, "deleted": True})

    try:
        record = set_organization_model_label(current_user.organization_id, model_id, str(label))
        return jsonify({
            "ok": True,
            "id": record.id,
            "organization_id": record.organization_id,
            "model_id": record.model_id,
            "label": record.label,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Failed to update organization model label: %s", exc)
        return jsonify({"error": "Failed to update model label."}), 500


@api.delete("/api/organization/model-labels/<model_id>")
def delete_org_model_label_route(model_id: str):
    """Delete a custom label/nickname for a model in the admin's organization.
    Exclusive for organization admins ONLY."""
    current_user, error = _require_org_admin()
    if error:
        return error

    deleted = delete_organization_model_label(current_user.organization_id, model_id)
    return jsonify({"ok": True, "model_id": model_id, "deleted": deleted})




def _get_current_user() -> User | None:
    user_id = session.get("user_id")
    token = session.get("session_token")
    if not user_id or not token:
        return None
    return User.query.filter_by(id=user_id, session_token=token, is_active=True).first()


def _get_frontend_base_url() -> str:
    origin = request.headers.get("Origin") or request.headers.get("Referer") or ""
    if origin.startswith("http://") or origin.startswith("https://"):
        return origin.rstrip("/")
    return "http://localhost:8080"


def _build_invitation_link(token: str) -> str:
    return f"{_get_frontend_base_url()}/signup?token={token}"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _require_superadmin():
    current_user = _get_current_user()
    if not current_user:
        return None, (jsonify({"error": "Unauthorized"}), 401)
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin":
        return None, (jsonify({"error": "Forbidden"}), 403)
    return current_user, None


def _require_admin():
    current_user = _get_current_user()
    if not current_user:
        return None, (jsonify({"error": "Unauthorized"}), 401)
    role_name = current_user.role.name if current_user.role else ""
    if role_name not in ["admin", "superadmin"]:
        return None, (jsonify({"error": "Forbidden"}), 403)
    return current_user, None


def _require_org_admin():
    """Requires the user to be an organization admin (role 'admin' with an organization_id).
    Exclusive for organization admins only (regular members and superadmins are not organization admins)."""
    current_user, error = _require_auth()
    if error:
        return None, error
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "admin" or not current_user.organization_id:
        return None, (jsonify({"error": "This feature is exclusive to organization admins."}), 403)
    return current_user, None


def _require_auth():
    current_user = _get_current_user()
    if not current_user:
        return None, (jsonify({"error": "Unauthorized"}), 401)
    return current_user, None

def _require_flow_access(flow_id: str):
    current_user, error = _require_auth()
    if error:
        return None, error
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return None, (jsonify({"error": "Flow not found"}), 404)

    if flow.created_by_user_id:
        if flow.created_by_user_id == current_user.id:
            return current_user, None
        return None, (jsonify({"error": "Forbidden"}), 403)
    if current_user.role.name == "superadmin":
        return current_user, None

    if flow.organization_id and flow.organization_id == current_user.organization_id:
        return current_user, None
        
    access = OrganizationFlowAccess.query.filter_by(
        organization_id=current_user.organization_id,
        flow_id=flow.id
    ).first()
    
    if not access:
        return None, (jsonify({"error": "Forbidden"}), 403)
    return current_user, None

def _require_form_access(form_id: str):
    current_user, error = _require_auth()
    if error:
        return None, error
    form = find_form_by_id_or_slug(form_id)
    if not form:
        return None, (jsonify({"error": "Form not found"}), 404)

    if form.created_by_user_id:
        if form.created_by_user_id == current_user.id:
            return current_user, None
        return None, (jsonify({"error": "Forbidden"}), 403)
    if current_user.role.name == "superadmin":
        return current_user, None

    if form.organization_id and form.organization_id == current_user.organization_id:
        return current_user, None
        
    allowed_flow_ids = {
        access.flow_id for access in OrganizationFlowAccess.query.filter_by(
            organization_id=current_user.organization_id
        ).all()
    }
    allowed_flow_ids.update(
        flow.id for flow in Flow.query.filter_by(created_by_user_id=current_user.id).all()
    )
    allowed_flows = Flow.query.filter(Flow.id.in_(allowed_flow_ids)).all()
    
    for flow in allowed_flows:
        for step in flow.form_steps:
            if step.form_id == form.id:
                return current_user, None
                
    return None, (jsonify({"error": "Forbidden"}), 403)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@api.post("/api/auth/login")
def auth_login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    user = User.query.filter_by(email=email, is_active=True).first()
    if not user or not check_password_hash(user.password_hash, password):
        return jsonify({"error": "Invalid email or password"}), 401

    session.clear()
    token = str(uuid4())
    session["user_id"] = user.id
    session["session_token"] = token
    session.permanent = bool(data.get("remember_me", False))
    user.session_token = token
    db.session.commit()
    
    capabilities = sorted(list(diagnostic_policy_for(user)))
    
    return jsonify({
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role.name if user.role else None,
        "organization_id": user.organization_id,
        "diagnostic_capabilities": capabilities,
    })


@api.post("/api/auth/signup")
def auth_signup():
    """Create an individual trial account in the shared PromptFlow Demo org."""
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    if not name or not email or len(password) < 8:
        return jsonify({"error": "Name, email, and a password of at least 8 characters are required."}), 400
    if User.query.filter_by(email=email).first():
        return jsonify({"error": "An account with this email already exists."}), 409
    role = Role.query.filter_by(name="member").first()
    if not role:
        return jsonify({"error": "Sign-up is temporarily unavailable."}), 503
    org = Organization.query.filter_by(slug="promptflow-demo").first()
    if not org:
        org = Organization(name="PromptFlow Demo", slug="promptflow-demo", code="PFDEMO")
        db.session.add(org)
        db.session.flush()
        # Give trial accounts a small curated selection of existing sample flows.
    existing_access_ids = {a.flow_id for a in OrganizationFlowAccess.query.filter_by(organization_id=org.id).all()}
    for flow in Flow.query.filter_by(is_active=True).filter(Flow.created_by_user_id.is_(None)).order_by(Flow.name.asc()).all():
        if len(existing_access_ids) >= 5:
            break
        if flow.id not in existing_access_ids:
            db.session.add(OrganizationFlowAccess(organization_id=org.id, flow_id=flow.id))
            existing_access_ids.add(flow.id)
    org.allow_user_create_flows = True
    user = User(name=name, email=email, password_hash=generate_password_hash(password), role_id=role.id, organization_id=org.id)
    db.session.add(user)
    db.session.commit()
    return jsonify({"message": "Account created. You can now log in."}), 201


@api.post("/api/auth/logout")
def auth_logout():
    current_user = _get_current_user()
    if current_user:
        current_user.session_token = None
        db.session.commit()
    session.clear()
    return jsonify({"ok": True})


def user_can_create_flows(user: User | None) -> bool:
    if not user:
        return False
    role = user.role.name if user.role else ""
    if role in ["admin", "superadmin"]:
        return True
    org = user.organization
    if not org and user.organization_id:
        org = Organization.query.get(user.organization_id)
    # If config in organization is checked, this will override the member-level
    if org and getattr(org, "allow_user_create_flows", False):
        return True
    # If config in organization is unchecked, config in user can override this
    if getattr(user, "can_create_flows", None) is True:
        return True
    return False


def user_can_share_flows(user: User | None) -> bool:
    if not user:
        return False
    role = user.role.name if user.role else ""
    if role in ["admin", "superadmin"]:
        return True
    org = user.organization
    if not org and user.organization_id:
        org = Organization.query.get(user.organization_id)
    # If config in organization is checked, this will override the member-level
    if org and getattr(org, "allow_user_share_flows", False):
        return True
    # If config in organization is unchecked, config in user can override this
    if getattr(user, "can_share_flows", None) is True:
        return True
    return False


def user_can_manage_flow(user: User | None, flow: Flow) -> bool:
    """Flow creators may compose their personal flows and authorized org flows."""
    if not user:
        return False
    role = user.role.name if user.role else ""
    if flow.created_by_user_id:
        return flow.created_by_user_id == user.id and user_can_create_flows(user)
    if role == "superadmin":
        return True
    if not flow.organization_id or flow.organization_id != user.organization_id:
        return False
    return role == "admin" or user_can_create_flows(user)


def user_can_manage_form(user: User | None, form: Form) -> bool:
    if not user:
        return False
    role = user.role.name if user.role else ""
    if form.created_by_user_id:
        return form.created_by_user_id == user.id and user_can_create_flows(user)
    return role in ["admin", "superadmin"] and (role == "superadmin" or form.organization_id == user.organization_id)


@api.get("/api/auth/me")
def auth_me():
    user = _get_current_user()
    if not user:
        return jsonify({"error": "Not authenticated"}), 401

    if not user or not user.is_active:
        session.clear()
        return jsonify({"error": "Not authenticated"}), 401

    capabilities = sorted(list(diagnostic_policy_for(user)))

    org_settings = None
    if user.organization:
        org_settings = {
            "auto_next_step": bool(getattr(user.organization, "auto_next_step", False)),
            "allow_user_create_flows": bool(getattr(user.organization, "allow_user_create_flows", False)),
            "allow_user_share_flows": bool(getattr(user.organization, "allow_user_share_flows", False)),
        }

    return jsonify({
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role.name if user.role else None,
        "organization_id": user.organization_id,
        "diagnostic_capabilities": capabilities,
        "can_create_flows": user_can_create_flows(user),
        "can_share_flows": user_can_share_flows(user),
        "organization_settings": org_settings,
    })


@api.post("/api/auth/change-password")
def change_password():
    user = _get_current_user()
    if not user:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    current_password = data.get("current_password") or ""
    new_password = data.get("new_password") or ""
    confirm_password = data.get("confirm_password") or ""

    if not current_password or not new_password or not confirm_password:
        return jsonify({"error": "All password fields are required."}), 400

    if new_password != confirm_password:
        return jsonify({"error": "New passwords do not match."}), 400

    if not check_password_hash(user.password_hash, current_password):
        return jsonify({"error": "Invalid current password."}), 400

    user.password_hash = generate_password_hash(new_password)
    db.session.commit()

    return jsonify({"ok": True, "message": "Password changed successfully."})


@api.post("/api/auth/forgot-password")
def forgot_password():
    import random

    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()

    if not email:
        return jsonify({"error": "Email is required."}), 400

    user = User.query.filter_by(email=email, is_active=True).first()
    if user:
        # Invalidate old OTPs
        PasswordResetOTP.query.filter_by(user_id=user.id, verified_at=None).delete()

        # Generate OTP
        otp_code = "".join([str(random.randint(0, 9)) for _ in range(6)])
        otp_hash = sha256(otp_code.encode("utf-8")).hexdigest()
        expires_at = _utcnow() + timedelta(minutes=10)

        otp_record = PasswordResetOTP(
            user_id=user.id,
            otp_hash=otp_hash,
            expires_at=expires_at,
            attempts=0
        )
        db.session.add(otp_record)
        db.session.commit()

        try:
            send_password_reset_email(to_email=user.email, to_name=user.name, otp_code=otp_code)
        except Exception as e:
            print("========== EMAIL ERROR ==========")
            print("Error:", str(e))
            print("=================================")

    return jsonify({"ok": True, "message": "If an account exists, a verification code has been sent."})


@api.post("/api/auth/forgot-password/verify-otp")
def verify_otp():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    otp = (data.get("otp") or "").strip()

    if not email or not otp:
        return jsonify({"error": "Email and OTP are required."}), 400

    user = User.query.filter_by(email=email, is_active=True).first()
    if not user:
        return jsonify({"error": "Invalid email or OTP."}), 400

    otp_record = PasswordResetOTP.query.filter_by(user_id=user.id, verified_at=None).order_by(PasswordResetOTP.created_at.desc()).first()
    if not otp_record:
        return jsonify({"error": "Invalid email or OTP."}), 400

    if otp_record.attempts >= 5:
        return jsonify({"error": "Maximum verification attempts exceeded."}), 400

    if _utcnow() > _ensure_utc(otp_record.expires_at):
        return jsonify({"error": "OTP has expired."}), 400

    input_hash = sha256(otp.encode("utf-8")).hexdigest()
    if otp_record.otp_hash != input_hash:
        otp_record.attempts += 1
        db.session.commit()
        return jsonify({"error": "Invalid email or OTP."}), 400

    # Mark OTP as verified
    otp_record.verified_at = _utcnow()
    
    # Generate restricted, short-lived reset token
    reset_token = uuid4().hex
    # Save the reset token hash in the session or db. Let's store it in session for restricted reset auth
    session[f"reset_token_{reset_token}"] = {
        "user_id": user.id,
        "expires_at": (_utcnow() + timedelta(minutes=10)).isoformat(),
        "otp_record_id": otp_record.id
    }
    db.session.commit()

    return jsonify({"ok": True, "reset_token": reset_token})


@api.post("/api/auth/forgot-password/reset")
def reset_password():
    data = request.get_json(silent=True) or {}
    reset_token = data.get("reset_token") or ""
    new_password = data.get("new_password") or ""

    if not reset_token or not new_password:
        return jsonify({"error": "Reset token and new password are required."}), 400

    token_data = session.get(f"reset_token_{reset_token}")
    if not token_data:
        return jsonify({"error": "Invalid or expired reset token."}), 400

    expires_at = datetime.fromisoformat(token_data["expires_at"])
    if _utcnow() > _ensure_utc(expires_at):
        session.pop(f"reset_token_{reset_token}", None)
        return jsonify({"error": "Reset token has expired."}), 400

    user_id = token_data["user_id"]
    user = User.query.get(user_id)
    if not user or not user.is_active:
        session.pop(f"reset_token_{reset_token}", None)
        return jsonify({"error": "User not found or inactive."}), 400

    # Update password
    user.password_hash = generate_password_hash(new_password)
    
    # Invalidate session token to force log out of other devices
    user.session_token = None
    
    # Invalidate reset token & session
    session.pop(f"reset_token_{reset_token}", None)

    db.session.commit()
    return jsonify({"ok": True, "message": "Password reset successfully."})


# ---------------------------------------------------------------------------

@api.get("/health")
def health_check():
    return jsonify({"status": "ok"})


@api.get("/api")
def api_root():
    return jsonify(
        {
            "message": "PromptFlow backend is running.",
            "endpoints": ["/health", "/api/forms", "/api/flows"],
        }
    )


@api.get("/api/forms")
def list_forms():
    current_user, error = _require_auth()
    if error:
        return error
        
    all_forms = [form.model_dump() for form in list_all_forms()]
    db_forms = {f.slug: f for f in Form.query.all()}
    for f in all_forms:
        f_id = f.get("id")
        db_f = db_forms.get(f_id)
        f["organization_id"] = db_f.organization_id if db_f else None
        f["created_by_user_id"] = db_f.created_by_user_id if db_f else None
        f["scope"] = "personal" if (db_f and db_f.created_by_user_id) else ("organization" if (db_f and db_f.organization_id) else "global")
    
    if current_user.role.name == "superadmin":
        items = [f for f in all_forms if not f.get("created_by_user_id") or f.get("created_by_user_id") == current_user.id]
    else:
        org_form_slugs = {
            f.slug for f in Form.query.filter_by(organization_id=current_user.organization_id).all()
        } if current_user.organization_id else set()

        allowed_flow_ids = {
            access.flow_id for access in OrganizationFlowAccess.query.filter_by(
                organization_id=current_user.organization_id
            ).all()
        } if current_user.organization_id else set()
        allowed_flow_ids.update(
            flow.id for flow in Flow.query.filter_by(created_by_user_id=current_user.id).all()
        )
        allowed_flows = Flow.query.filter(Flow.id.in_(allowed_flow_ids)).all() if allowed_flow_ids else []
        
        allowed_form_slugs = set(org_form_slugs)
        for flow in allowed_flows:
            for step in flow.form_steps:
                if step.form:
                    allowed_form_slugs.add(step.form.slug)
                    
        items = [f for f in all_forms if f.get("id") in allowed_form_slugs]
        
    return jsonify({"items": items, "count": len(items)})


@api.get("/api/forms/<form_id>")
def get_form(form_id: str):
    _, error = _require_form_access(form_id)
    if error:
        return error
    try:
        form = load_form(form_id)
        db_f = find_form_by_id_or_slug(form_id)
        data = form.model_dump()
        data["scope"] = "personal" if (db_f and db_f.created_by_user_id) else ("organization" if (db_f and db_f.organization_id) else "global")
        data["organization_id"] = db_f.organization_id if db_f else None
        data["created_by_user_id"] = db_f.created_by_user_id if db_f else None
        return jsonify(data)
    except FormNotFoundError:
        return (
            jsonify(
                {
                    "error": f"Form '{form_id}' not found.",
                    "code": "form_not_found",
                    "hint": (
                        "This form is not available in the database and no matching "
                        "backend/forms asset was found. If this form is expected, seed "
                        "the backend or save the form from the admin UI."
                    ),
                }
            ),
            404,
        )
    except InvalidFormError as exc:
        return (
            jsonify(
                {
                    "error": str(exc),
                    "code": "invalid_form_definition",
                    "hint": (
                        "The form exists, but its JSON definition could not be parsed. "
                        "Check the stored content_json or the .form.json asset."
                    ),
                }
            ),
            422,
        )
    return jsonify(form.model_dump(by_alias=True))


def _resolve_form_content(form: Form) -> str | None:
    if form.content_json:
        return form.content_json
    if form.file_path:
        from services.form_service import _resolve_form_file_path
        resolved = _resolve_form_file_path(form.file_path)
        if resolved and resolved.is_file():
            try:
                return resolved.read_text(encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to read form file %s: %s", form.file_path, exc)
    return None


@api.get("/api/admin/forms/<form_id>")
def admin_form_detail(form_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    form = find_form_by_id_or_slug(form_id)
    if not form:
        return jsonify({"error": "Form not found"}), 404
    role_name = current_user.role.name if current_user.role else ""
    if form.created_by_user_id:
        if not user_can_manage_form(current_user, form):
            return jsonify({"error": "Forbidden"}), 403
    elif role_name not in ["admin", "superadmin"]:
        return jsonify({"error": "Forbidden: You can only edit your own forms."}), 403
    if role_name != "superadmin" and form.organization_id and form.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden: Access to this form is restricted to its organization."}), 403
    return jsonify(
        {
            "id": form.id,
            "name": form.name,
            "slug": form.slug,
            "description": form.description,
            "content_json": _resolve_form_content(form),
            "file_path": form.file_path,
            "is_active": form.is_active,
            "scope": "personal" if form.created_by_user_id else ("organization" if form.organization_id else "global"),
            "organization_id": form.organization_id,
            "created_by_user_id": form.created_by_user_id,
            "created_at": form.created_at.isoformat() if form.created_at else None,
            "updated_at": form.updated_at.isoformat() if form.updated_at else None,
        }
    )


@api.get("/api/admin/forms")
def admin_forms():
    current_user, error = _require_auth()
    if error:
        return error
    role_name = current_user.role.name if current_user.role else ""
    if role_name not in ["admin", "superadmin"] and not user_can_create_flows(current_user):
        return jsonify({"error": "Forbidden: Flow creation permission required."}), 403
    if role_name == "superadmin":
        forms = Form.query.filter(
            or_(Form.created_by_user_id.is_(None), Form.created_by_user_id == current_user.id)
        ).all()
    elif role_name == "admin":
        forms = Form.query.filter(
            or_(
                Form.organization_id == current_user.organization_id,
                (Form.organization_id.is_(None) & Form.created_by_user_id.is_(None)),
            )
        ).all()
    else:
        # In the member flow composer, only return forms personally owned by this member.
        forms = Form.query.filter_by(created_by_user_id=current_user.id).all()

    def sort_key(form):
        if form.flow_steps:
            primary_step = min(form.flow_steps, key=lambda s: s.flow.name)
            return (0, primary_step.flow.name, primary_step.step_number, form.name)
        return (1, "", 0, form.name)

    forms.sort(key=sort_key)

    items = [
        {
            "id": form.id,
            "name": form.name,
            "slug": form.slug,
            "description": form.description,
            "file_path": form.file_path,
            "content_json": _resolve_form_content(form),
            "is_active": form.is_active,
            "scope": "personal" if form.created_by_user_id else ("organization" if form.organization_id else "global"),
            "organization_id": form.organization_id,
            "created_by_user_id": form.created_by_user_id,
            "created_at": form.created_at.isoformat() if form.created_at else None,
            "updated_at": form.updated_at.isoformat() if form.updated_at else None,
            "flows": [s.flow.name for s in sorted(form.flow_steps, key=lambda s: s.flow.name)],
            "flow_details": [
                {"id": s.flow.id, "slug": s.flow.slug, "name": s.flow.name}
                for s in sorted(form.flow_steps, key=lambda s: s.flow.name)
            ],
        }
        for form in forms
    ]
    return jsonify({"items": items, "count": len(items)})


@api.post("/api/admin/forms")
def admin_form_create():
    current_user, error = _require_auth()
    if error:
        return error
    role_name = current_user.role.name if current_user.role else ""
    is_personal = role_name not in ["admin", "superadmin"]
    if is_personal and not user_can_create_flows(current_user):
        return jsonify({"error": "Forbidden: Flow creation permission required."}), 403
    if is_personal and not current_user.organization_id:
        return jsonify({"error": "Personal forms require an organization account."}), 400
    payload = request.get_json(silent=True) or {}
    try:
        form = create_form(
            name=(payload.get("name") or "").strip(),
            description=(payload.get("description") or "").strip() or None,
            content_json=payload.get("content_json") or "{}",
            is_active=bool(payload.get("is_active", True)),
            slug=(payload.get("slug") or None) if is_personal else None,
        )
        if role_name != "superadmin" and current_user.organization_id:
            if is_personal:
                form.created_by_user_id = current_user.id
            else:
                form.organization_id = current_user.organization_id
            db.session.commit()
        return jsonify({
            "item": {
                "id": form.id,
                "slug": form.slug,
                "scope": "personal" if form.created_by_user_id else ("organization" if form.organization_id else "global"),
                "organization_id": form.organization_id,
                "created_by_user_id": form.created_by_user_id,
            }
        }), 201
    except InvalidFormError as exc:
        return jsonify({"error": str(exc)}), 400
    except DuplicateFormError as exc:
        return jsonify({"error": str(exc)}), 409


@api.put("/api/admin/forms/<form_id>")
def admin_form_update(form_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    form = find_form_by_id_or_slug(form_id)
    if not form:
        return jsonify({"error": "Form not found"}), 404
    if not user_can_manage_form(current_user, form):
        return jsonify({"error": "Forbidden: You cannot modify forms outside your organization."}), 403
    payload = request.get_json(silent=True) or {}
    try:
        updated = update_form(
            form.id,
            name=(payload.get("name") or "").strip(),
            description=(payload.get("description") or "").strip() or None,
            content_json=payload.get("content_json") or "{}",
            is_active=bool(payload.get("is_active", True)),
        )
        return jsonify({"item": {"id": updated.id, "slug": updated.slug}})
    except FormNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except InvalidFormError as exc:
        return jsonify({"error": str(exc)}), 400


@api.delete("/api/admin/forms/<form_id>")
def admin_form_delete(form_id: str):
    current_user, error = _require_admin()
    if error:
        return error
    form = find_form_by_id_or_slug(form_id)
    if not form:
        return jsonify({"error": "Form not found"}), 404
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin" and form.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden: You cannot delete forms outside your organization."}), 403
    try:
        delete_form(form.id)
        return jsonify({"ok": True})
    except FormNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404


@api.post("/api/admin/forms/import-markdown")
def admin_forms_import_markdown():
    current_user, error = _require_admin()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    content = payload.get("content") or payload.get("file_path") or ""
    if not content:
        return jsonify({"error": "Missing 'content' or 'file_path' in request payload"}), 400
    try:
        imported_forms = import_forms_from_markdown(content)
        role_name = current_user.role.name if current_user.role else ""
        if role_name != "superadmin" and current_user.organization_id:
            for f in imported_forms:
                f.organization_id = current_user.organization_id
            db.session.commit()
        items = [{"id": f.id, "slug": f.slug, "name": f.name} for f in imported_forms]
        return jsonify({"items": items, "count": len(items)}), 201
    except MarkdownPromptParseError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to import markdown prompts: {exc}"}), 400


@api.post("/api/admin/forms/generate")
def admin_form_generate():
    current_user, error = _require_admin()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Please provide a description of the form to generate."}), 400
    model = payload.get("model") or "gpt-4o-mini"
    try:
        from services.form_generator_service import generate_form_from_prompt
        generated = generate_form_from_prompt(prompt, model=model)
        return jsonify({"item": generated}), 200
    except Exception as exc:
        logger.error("AI form generation failed: %s", exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500


@api.post("/api/forms/generate")
def member_form_generate():
    _, error = _require_auth()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Please provide a description of the form to generate."}), 400
    model = payload.get("model") or "gpt-4o-mini"
    try:
        from services.form_generator_service import generate_form_from_prompt
        generated = generate_form_from_prompt(prompt, model=model)
        return jsonify({"item": generated}), 200
    except Exception as exc:
        logger.error("Member AI form generation failed: %s", exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500


def _apply_debug_allowlist(debug: dict, capabilities: frozenset[str]) -> dict:
    """Second-pass filter: keep only debug keys that belong to an enabled capability.
    Prevents a newly-collected field from leaking if an executor is updated before
    the allowlist is updated.
    """
    allowed_keys: set[str] = set()
    for cap in capabilities:
        allowed_keys |= _CAPABILITY_DEBUG_KEYS.get(cap, set())
    return {k: v for k, v in debug.items() if k in allowed_keys}

def _recursive_redact(data):
    if isinstance(data, dict):
        new_data = {}
        for k, v in data.items():
            if any(secret in k.lower() for secret in ["authorization", "api_key", "token", "password", "secret", "cookie"]):
                new_data[k] = "[REDACTED]"
            else:
                new_data[k] = _recursive_redact(v)
        return new_data
    elif isinstance(data, list):
        return [_recursive_redact(i) for i in data]
    else:
        return data

def _format_execution_response(result_dump: dict, capabilities: frozenset[str]):
    # 1. Apply second-pass debug allowlist before anything else
    if "debug" in result_dump and isinstance(result_dump["debug"], dict):
        filtered_debug = _apply_debug_allowlist(result_dump["debug"], capabilities)
        if filtered_debug:
            result_dump["debug"] = filtered_debug
        else:
            del result_dump["debug"]
    elif "debug" in result_dump and not result_dump["debug"]:
        del result_dump["debug"]
    # 2. Recursively redact secret-like keys
    redacted = _recursive_redact(result_dump)
    # 3. Attach effective capabilities (always present, sorted)
    redacted["diagnostic_capabilities"] = sorted(list(capabilities))
    resp = jsonify(redacted)
    resp.headers["Cache-Control"] = "no-store"
    return resp

@api.post("/api/forms/<form_id>/execute")
def execute_form_route(form_id: str):
    current_user, error = _require_form_access(form_id)
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    capabilities = diagnostic_policy_for(current_user)
    model_override = payload.get("model_override") or payload.get("model") or payload.get("model_name")
    try:
        result = execute_form(
            form_id=form_id,
            values=payload.get("values") or {},
            diagnostic_capabilities=capabilities,
            user_id=str(current_user.id),
            role_name=current_user.role.name if current_user.role else None,
            model_override=model_override,
        )
    except FormNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        logger.error("Form execution failed form_id=%s: %s", form_id, exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500
    if current_app.config.get("SAVED_RESULTS_AUTO_SAVE", True):
        try:
            form_obj = load_form(form_id)
            form_name = form_obj.name if form_obj else form_id
            save_execution_result(
                user_id=str(current_user.id),
                organization_id=str(current_user.organization_id) if current_user.organization_id else None,
                source_type="form",
                source_id=form_id,
                source_name=form_name,
                input_summary=payload.get("values") or {},
                output_text=result.result,
            )
        except Exception as exc:
            logger.warning("Failed to auto-save form execution result: %s", exc)

    return _format_execution_response(result.model_dump(exclude_none=True), capabilities)


@api.post("/api/forms/adhoc/execute")
def execute_adhoc_form_route():
    current_user, error = _require_auth()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    form_def_raw = payload.get("form_definition")
    if not form_def_raw:
        return jsonify({"error": "Missing 'form_definition' in request payload"}), 400

    try:
        if isinstance(form_def_raw, str):
            form = PromptForm.model_validate_json(form_def_raw)
        else:
            form = PromptForm.model_validate(form_def_raw)
    except Exception as exc:
        return jsonify({"error": f"Invalid form definition: {exc}"}), 422

    capabilities = diagnostic_policy_for(current_user)
    model_override = payload.get("model_override") or payload.get("model") or payload.get("model_name")
    try:
        from services.form_executor import execute_adhoc_form
        result = execute_adhoc_form(
            form_def=form,
            values=payload.get("values") or {},
            diagnostic_capabilities=capabilities,
            user_id=str(current_user.id),
            role_name=current_user.role.name if current_user.role else None,
            model_override=model_override,
        )
    except Exception as exc:
        logger.error("Ad-hoc form execution failed: %s", exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500

    if current_app.config.get("SAVED_RESULTS_AUTO_SAVE", True):
        try:
            save_execution_result(
                user_id=str(current_user.id),
                organization_id=str(current_user.organization_id) if current_user.organization_id else None,
                source_type="form",
                source_id=form.id or "personal",
                source_name=form.name or "Personal Form",
                input_summary=payload.get("values") or {},
                output_text=result.result,
            )
        except Exception as exc:
            logger.warning("Failed to auto-save ad-hoc form execution result: %s", exc)

    return _format_execution_response(result.model_dump(exclude_none=True), capabilities)


@api.get("/api/flows")
def list_flows():
    current_user, error = _require_auth()
    if error:
        return error
        
    all_flows = [flow.model_dump() for flow in list_all_flows()]
    db_flows = Flow.query.all()
    slug_to_flow = {f.slug: f for f in db_flows if f.slug}
    id_to_flow = {f.id: f for f in db_flows if f.id}
    
    if current_user.role.name == "superadmin":
        raw_items = []
        for item in all_flows:
            db_flow = slug_to_flow.get(item.get("id")) or id_to_flow.get(item.get("id"))
            if not db_flow or not db_flow.created_by_user_id or db_flow.created_by_user_id == current_user.id:
                raw_items.append(item)
    else:
        allowed_flow_ids = {
            access.flow_id for access in OrganizationFlowAccess.query.filter_by(
                organization_id=current_user.organization_id
            ).all()
        }
        if current_user.organization_id:
            org_flows = Flow.query.filter_by(organization_id=current_user.organization_id).all()
            for of in org_flows:
                allowed_flow_ids.add(of.id)
        allowed_flow_ids.update(
            flow.id for flow in Flow.query.filter_by(created_by_user_id=current_user.id).all()
        )

        allowed_flow_slugs = {
            f.slug for f in Flow.query.filter(Flow.id.in_(allowed_flow_ids)).all() if f.slug
        }
        raw_items = [f for f in all_flows if f.get("id") in allowed_flow_slugs or f.get("id") in allowed_flow_ids]

    items = []
    for f in raw_items:
        f_copy = dict(f)
        db_f = slug_to_flow.get(f_copy.get("id")) or id_to_flow.get(f_copy.get("id"))
        if db_f:
            f_copy["dbId"] = db_f.id
            f_copy["organization_id"] = db_f.organization_id
            f_copy["scope"] = "personal" if db_f.created_by_user_id else ("organization" if db_f.organization_id else "global")
            f_copy["auto_next_step"] = db_f.auto_next_step
            f_copy["created_by_user_id"] = db_f.created_by_user_id
        else:
            f_copy["organization_id"] = None
            f_copy["scope"] = "global"
        items.append(f_copy)
        
    return jsonify({"items": items, "count": len(items)})


@api.get("/api/flows/<flow_id>")
def get_flow(flow_id: str):
    _, error = _require_flow_access(flow_id)
    if error:
        return error
    flow = load_flow(flow_id)
    data = flow.model_dump()
    db_flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if db_flow:
        auto_next = db_flow.auto_next_step
        if auto_next is None and db_flow.slug in ["stretch_guide", "stretch-guide"]:
            auto_next = True
        data["auto_next_step"] = auto_next
        data["organization_id"] = db_flow.organization_id
        data["scope"] = "personal" if db_flow.created_by_user_id else ("organization" if db_flow.organization_id else "global")
        data["created_by_user_id"] = db_flow.created_by_user_id
    elif flow_id in ["stretch_guide", "stretch-guide"]:
        data["auto_next_step"] = True
        data["scope"] = "global"
    else:
        data["scope"] = "global"
    return jsonify(data)


@api.post("/api/flows/<flow_id>/execute")
def run_flow(flow_id: str):
    current_user, error = _require_flow_access(flow_id)
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    capabilities = diagnostic_policy_for(current_user)
    model_override = payload.get("model_override") or payload.get("model")
    try:
        result = execute_flow(
            flow_id=flow_id,
            values=payload.get("values"),
            context=payload.get("context"),
            step_id=payload.get("step_id"),
            model_override=model_override,
            diagnostic_capabilities=capabilities,
            user_id=str(current_user.id),
            role_name=current_user.role.name if current_user.role else None,
        )
    except FlowNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        logger.error("Flow execution failed flow_id=%s: %s", flow_id, exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500
    if current_app.config.get("SAVED_RESULTS_AUTO_SAVE", True):
        try:
            flow_obj = load_flow(flow_id)
            if flow_obj and flow_obj.steps:
                sorted_steps = sorted(flow_obj.steps, key=lambda s: s.sequence)
                executed_step_id = payload.get("step_id") or sorted_steps[0].id
                is_last_step = (executed_step_id == sorted_steps[-1].id)
                
                if is_last_step:
                    flow_name = flow_obj.name if flow_obj else flow_id
                    last_step_result = result.steps[-1].result if result.steps else ""
                    save_execution_result(
                        user_id=str(current_user.id),
                        organization_id=str(current_user.organization_id) if current_user.organization_id else None,
                        source_type="flow",
                        source_id=flow_id,
                        source_name=flow_name,
                        input_summary={"values": payload.get("values"), "context": payload.get("context")},
                        output_text=last_step_result,
                    )
        except Exception as exc:
            logger.warning("Failed to auto-save flow execution result: %s", exc)

    return _format_execution_response(result.model_dump(exclude_none=True), capabilities)


@api.get("/api/outputs/<flow_id>/<path:filename>")
def serve_output_file(flow_id: str, filename: str):
    from flask import send_from_directory
    from services.flow_executor import OUTPUTS_DIR
    output_dir = OUTPUTS_DIR / flow_id
    return send_from_directory(output_dir, filename)


@api.get("/api/admin/flows")
def admin_flows():
    current_user, error = _require_admin()
    if error:
        return error
    role_name = current_user.role.name if current_user.role else ""
    if role_name == "superadmin":
        flows = Flow.query.filter(Flow.created_by_user_id.is_(None)).order_by(Flow.name.asc()).all()
    else:
        flows = Flow.query.filter(
            or_(
                Flow.organization_id == current_user.organization_id,
                (Flow.organization_id.is_(None) & Flow.created_by_user_id.is_(None)),
            )
        ).order_by(Flow.name.asc()).all()
    items = [
        {
            "id": flow.id,
            "name": flow.name,
            "slug": flow.slug,
            "description": flow.description,
            "file_path": flow.file_path,
            "is_active": flow.is_active,
            "scope": "personal" if flow.created_by_user_id else ("organization" if flow.organization_id else "global"),
            "organization_id": flow.organization_id,
            "created_by_user_id": flow.created_by_user_id,
            "auto_next_step": flow.auto_next_step,
            "model_configuration": flow.model_configuration,
            "created_at": flow.created_at.isoformat() if flow.created_at else None,
            "updated_at": flow.updated_at.isoformat() if flow.updated_at else None,
        }
        for flow in flows
    ]
    return jsonify({"items": items, "count": len(items)})


@api.get("/api/admin/flows/<flow_id>")
def admin_flow_detail(flow_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return jsonify({"error": "Flow not found"}), 404
    role_name = current_user.role.name if current_user.role else ""
    if role_name not in ["admin", "superadmin"] and not user_can_manage_flow(current_user, flow):
        return jsonify({"error": "Forbidden: Flow creation permission required."}), 403
    if flow.created_by_user_id and flow.created_by_user_id != current_user.id:
        return jsonify({"error": "Forbidden"}), 403
    if role_name != "superadmin" and flow.organization_id and flow.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden: Access to this flow is restricted to its organization."}), 403
    steps = [
        {
            "flow_id": step.flow_id,
            "form_id": step.form_id,
            "form_name": step.form.name if step.form else None,
            "form_slug": step.form.slug if step.form else None,
            "form_created_by_user_id": step.form.created_by_user_id if step.form else None,
            "step_number": step.step_number,
            "is_required": step.is_required,
        }
        for step in sorted(flow.form_steps, key=lambda item: item.step_number)
    ]
    return jsonify(
        {
            "id": flow.id,
            "name": flow.name,
            "slug": flow.slug,
            "description": flow.description,
            "content_json": flow.content_json,
            "file_path": flow.file_path,
            "is_active": flow.is_active,
            "scope": "personal" if flow.created_by_user_id else ("organization" if flow.organization_id else "global"),
            "organization_id": flow.organization_id,
            "created_by_user_id": flow.created_by_user_id,
            "auto_next_step": flow.auto_next_step,
            "model_configuration": flow.model_configuration,
            "steps": steps,
            "created_at": flow.created_at.isoformat() if flow.created_at else None,
            "updated_at": flow.updated_at.isoformat() if flow.updated_at else None,
        }
    )


@api.post("/api/admin/flows")
def admin_flow_create():
    current_user, error = _require_auth()
    if error:
        return error
    if not user_can_create_flows(current_user):
        return jsonify({"error": "Forbidden: You do not have permission to create flows."}), 403
    payload = request.get_json(silent=True) or {}
    role_name = current_user.role.name if current_user.role else ""
    is_personal = role_name not in ["admin", "superadmin"]
    if is_personal and current_user.organization and current_user.organization.slug == "promptflow-demo":
        if Flow.query.filter_by(created_by_user_id=current_user.id).count() >= 1:
            return jsonify({"error": "Demo accounts can create one flow."}), 403
    org_id = current_user.organization_id if role_name == "admin" else None
    if role_name != "superadmin" and not current_user.organization_id:
        return jsonify({"error": "A flow must belong to an organization or a signed-in user."}), 400
    try:
        flow = create_flow(
            name=(payload.get("name") or "").strip(),
            description=(payload.get("description") or "").strip() or None,
            content_json=payload.get("content_json") or "{}",
            model_configuration=payload.get("model_configuration"),
            is_active=bool(payload.get("is_active", True)),
        )
        if org_id:
            flow.organization_id = org_id
            access = OrganizationFlowAccess(organization_id=org_id, flow_id=flow.id)
            db.session.add(access)
        if is_personal:
            flow.created_by_user_id = current_user.id
        if "auto_next_step" in payload:
            flow.auto_next_step = bool(payload["auto_next_step"]) if payload["auto_next_step"] is not None else None
        db.session.commit()
        return jsonify({
            "item": {
                "id": flow.id,
                "slug": flow.slug,
                "scope": "personal" if flow.created_by_user_id else ("organization" if flow.organization_id else "global"),
                "organization_id": flow.organization_id,
                "created_by_user_id": flow.created_by_user_id,
            }
        }), 201
    except InvalidFlowError as exc:
        return jsonify({"error": str(exc)}), 400
    except DuplicateFlowError as exc:
        return jsonify({"error": str(exc)}), 409


@api.put("/api/admin/flows/<flow_id>")
def admin_flow_update(flow_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return jsonify({"error": "Flow not found"}), 404
    role_name = current_user.role.name if current_user.role else ""
    if not user_can_manage_flow(current_user, flow):
        return jsonify({"error": "Forbidden: You cannot modify flows outside your organization."}), 403
    payload = request.get_json(silent=True) or {}
    try:
        updated = update_flow(
            flow.id,
            name=(payload.get("name") or "").strip(),
            description=(payload.get("description") or "").strip() or None,
            content_json=payload.get("content_json") or "{}",
            model_configuration=payload.get("model_configuration"),
            is_active=bool(payload.get("is_active", True)),
        )
        if "auto_next_step" in payload:
            flow.auto_next_step = bool(payload["auto_next_step"]) if payload["auto_next_step"] is not None else None
            db.session.commit()
        return jsonify({"item": {"id": updated.id, "slug": updated.slug}})
    except FlowNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except InvalidFlowError as exc:
        return jsonify({"error": str(exc)}), 400


@api.delete("/api/admin/flows")
@api.delete("/api/admin/flows/")
def admin_flow_delete_empty():
    current_user, error = _require_admin()
    if error:
        return error
    return jsonify({"ok": True, "message": "No flow ID specified"}), 200


@api.delete("/api/admin/flows/<flow_id>")
def admin_flow_delete(flow_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    if not flow_id or not flow_id.strip():
        role_name = current_user.role.name if current_user.role else ""
        if role_name not in ["admin", "superadmin"]:
            return jsonify({"error": "Forbidden"}), 403
        return jsonify({"ok": True, "message": "No flow ID specified"}), 200
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return jsonify({"ok": True, "message": "Flow not found or already deleted"}), 200
    role_name = current_user.role.name if current_user.role else ""
    if flow.created_by_user_id:
        if flow.created_by_user_id != current_user.id:
            return jsonify({"error": "Forbidden: You can only delete your own personal flows."}), 403
    elif role_name not in ["admin", "superadmin"]:
        return jsonify({"error": "Forbidden"}), 403
    elif role_name != "superadmin" and flow.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden: You cannot delete flows outside your organization."}), 403
    try:
        delete_flow(flow.id)
        return jsonify({"ok": True})
    except FlowNotFoundError:
        return jsonify({"ok": True, "message": "Flow not found or already deleted"}), 200


@api.post("/api/admin/flows/<flow_id>/steps")
def admin_flow_add_step(flow_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return jsonify({"error": "Flow not found"}), 404
    if not user_can_manage_flow(current_user, flow):
        return jsonify({"error": "Forbidden: You cannot modify flows outside your organization."}), 403
    payload = request.get_json(silent=True) or {}
    form_id = (payload.get("form_id") or "").strip()
    is_required = bool(payload.get("is_required", True))
    if not form_id:
        return jsonify({"error": "form_id is required."}), 400
    form = find_form_by_id_or_slug(form_id)
    if not form:
        return jsonify({"error": "Form not found"}), 404
    if form.created_by_user_id and form.created_by_user_id != current_user.id:
        return jsonify({"error": "Personal forms can only be used by their creator."}), 403
    if form.created_by_user_id and not flow.created_by_user_id:
        return jsonify({"error": "Personal forms can only be added to personal flows."}), 400
    next_step_number = db.session.query(db.func.max(FlowFormStep.step_number)).filter_by(flow_id=flow.id).scalar() or 0
    db.session.add(
        FlowFormStep(
            flow_id=flow.id,
            form_id=form.id,
            step_number=next_step_number + 1,
            is_required=is_required,
        )
    )
    db.session.commit()
    return jsonify({"ok": True})


@api.delete("/api/admin/flows/<flow_id>/steps/<form_id>")
def admin_flow_remove_step(flow_id: str, form_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return jsonify({"error": "Flow not found"}), 404
    if not user_can_manage_flow(current_user, flow):
        return jsonify({"error": "Forbidden: You cannot modify flows outside your organization."}), 403
    step = FlowFormStep.query.filter_by(flow_id=flow.id, form_id=form_id).first()
    if not step:
        return jsonify({"error": "Step not found"}), 404
    db.session.delete(step)
    db.session.commit()
    return jsonify({"ok": True})


@api.put("/api/admin/flows/<flow_id>/steps/reorder")
def admin_flow_reorder_steps(flow_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    flow = Flow.query.filter((Flow.id == flow_id) | (Flow.slug == flow_id)).first()
    if not flow:
        return jsonify({"error": "Flow not found"}), 404
    if not user_can_manage_flow(current_user, flow):
        return jsonify({"error": "Forbidden: You cannot modify flows outside your organization."}), 403
    payload = request.get_json(silent=True) or {}
    steps_data = payload.get("steps", [])
    if not isinstance(steps_data, list):
        return jsonify({"error": "steps must be a list."}), 400
        
    for existing_step in flow.form_steps:
        db.session.delete(existing_step)
    
    db.session.flush()

    for i, step_info in enumerate(steps_data):
        form_id = step_info.get("form_id")
        is_required = bool(step_info.get("is_required", True))
        if not form_id:
            continue
        
        form = find_form_by_id_or_slug(form_id)
        if not form:
            db.session.rollback()
            return jsonify({"error": f"Form not found: {form_id}"}), 404
            
        new_step = FlowFormStep(
            flow_id=flow.id,
            form_id=form.id,
            step_number=i + 1,
            is_required=is_required,
        )
        db.session.add(new_step)
        
    db.session.commit()
    return jsonify({"ok": True})

    for existing_step in flow.form_steps:
        db.session.delete(existing_step)
    
    db.session.flush()

    for i, step_info in enumerate(steps_data):
        form_id = step_info.get("form_id")
        is_required = bool(step_info.get("is_required", True))
        if not form_id:
            continue
        
        form = find_form_by_id_or_slug(form_id)
        if not form:
            db.session.rollback()
            return jsonify({"error": f"Form not found: {form_id}"}), 404
            
        new_step = FlowFormStep(
            flow_id=flow.id,
            form_id=form.id,
            step_number=i + 1,
            is_required=is_required,
        )
        db.session.add(new_step)
        
    db.session.commit()
    return jsonify({"ok": True})


@api.get("/api/organizations")
def list_organizations():
    items = [
        {
            "id": organization.id,
            "name": organization.name,
            "slug": organization.slug,
            "code": organization.code,
            "is_active": organization.is_active,
            "created_at": organization.created_at.isoformat() if organization.created_at else None,
            "updated_at": organization.updated_at.isoformat() if organization.updated_at else None,
        }
        for organization in Organization.query.order_by(Organization.name.asc()).all()
    ]
    return jsonify({"items": items, "count": len(items)})


@api.get("/api/admin/organizations")
def admin_organizations():
    return list_organizations()

@api.get("/api/organizations/<organization_id>")
def get_organization(organization_id: str):
    current_user = _get_current_user()
    if not current_user:
        return jsonify({"error": "Unauthorized"}), 401

    role_name = current_user.role.name if current_user.role else ""
    if role_name not in ["admin", "superadmin"]:
        return jsonify({"error": "Forbidden"}), 403

    if role_name != "superadmin" and current_user.organization_id != organization_id:
        return jsonify({"error": "Forbidden"}), 403

    organization = Organization.query.get_or_404(organization_id)
    return _serialize_organization_detail(organization)


@api.put("/api/organizations/<organization_id>")
def update_organization(organization_id: str):
    current_user = _get_current_user()
    if not current_user:
        return jsonify({"error": "Unauthorized"}), 401

    role_name = current_user.role.name if current_user.role else ""
    if role_name not in ["admin", "superadmin"]:
        return jsonify({"error": "Forbidden"}), 403

    if role_name != "superadmin" and current_user.organization_id != organization_id:
        return jsonify({"error": "Forbidden"}), 403

    organization = Organization.query.get_or_404(organization_id)
    data = request.get_json(silent=True) or {}

    if "auto_next_step" in data:
        organization.auto_next_step = bool(data["auto_next_step"])
    if "allow_user_create_flows" in data:
        allow_create = bool(data["allow_user_create_flows"])
        if allow_create != bool(organization.allow_user_create_flows):
            organization.allow_user_create_flows = allow_create
            for member in organization.users:
                if member.role and member.role.name not in ["admin", "superadmin"]:
                    member.can_create_flows = allow_create

    if "allow_user_share_flows" in data:
        allow_share = bool(data["allow_user_share_flows"])
        if allow_share != bool(organization.allow_user_share_flows):
            organization.allow_user_share_flows = allow_share
            for member in organization.users:
                if member.role and member.role.name not in ["admin", "superadmin"]:
                    member.can_share_flows = allow_share

    db.session.commit()
    return _serialize_organization_detail(organization)


@api.get("/api/admin/organizations/<organization_id>")
def admin_organization_detail(organization_id: str):
    current_user = _get_current_user()
    if not current_user:
        return jsonify({"error": "Unauthorized"}), 401
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin":
        return jsonify({"error": "Forbidden"}), 403

    organization = Organization.query.get_or_404(organization_id)
    return _serialize_organization_detail(organization)


@api.post("/api/admin/organizations/<organization_id>/flows")
def admin_organization_add_flow(organization_id: str):
    current_user = _get_current_user()
    if not current_user:
        return jsonify({"error": "Unauthorized"}), 401
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin":
        return jsonify({"error": "Forbidden"}), 403

    data = request.get_json(silent=True) or {}
    flow_id = (data.get("flow_id") or "").strip()
    if not flow_id:
        return jsonify({"error": "flow_id is required."}), 400

    organization = Organization.query.get_or_404(organization_id)
    flow = Flow.query.get_or_404(flow_id)
    if flow.created_by_user_id:
        return jsonify({"error": "Personal flows cannot be assigned to an organization."}), 400
    existing = OrganizationFlowAccess.query.filter_by(
        organization_id=organization.id,
        flow_id=flow.id,
    ).first()
    if existing:
        return jsonify({"ok": True, "message": "Flow already assigned."})

    access = OrganizationFlowAccess(
        organization_id=organization.id,
        flow_id=flow.id,
    )
    db.session.add(access)
    db.session.commit()
    return jsonify({"ok": True, "message": "Flow assigned."}), 201


@api.delete("/api/admin/organizations/<organization_id>/flows/<flow_id>")
def admin_organization_remove_flow(organization_id: str, flow_id: str):
    current_user = _get_current_user()
    if not current_user:
        return jsonify({"error": "Unauthorized"}), 401
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin":
        return jsonify({"error": "Forbidden"}), 403

    access = OrganizationFlowAccess.query.filter_by(
        organization_id=organization_id,
        flow_id=flow_id,
    ).first()
    if not access:
        return jsonify({"error": "Assignment not found"}), 404
    db.session.delete(access)
    db.session.commit()
    return jsonify({"ok": True})

@api.post("/api/admin/organizations")
def admin_create_organization():
    current_user = _get_current_user()
    if not current_user:    
        return jsonify({"error": "Unauthorized"}), 401
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin":
        return jsonify({"error": "Forbidden"}), 403
    return _create_organization_from_request()


@api.put("/api/admin/organizations/<organization_id>")
def admin_update_organization(organization_id: str):
    current_user = _get_current_user()
    if not current_user:
        return jsonify({"error": "Unauthorized"}), 401
    role_name = current_user.role.name if current_user.role else ""
    if role_name != "superadmin":
        return jsonify({"error": "Forbidden"}), 403

    organization = Organization.query.get_or_404(organization_id)
    data = request.get_json(silent=True) or {}

    name = (data.get("name") or "").strip()
    slug = (data.get("slug") or "").strip().lower()
    code = (data.get("code") or "").strip().upper()
    is_active = data.get("is_active", organization.is_active)

    if not name:
        return jsonify({"error": "Organization name is required."}), 400
    if not slug:
        return jsonify({"error": "Organization slug is required."}), 400
    if not code:
        return jsonify({"error": "Organization code is required."}), 400

    # Check for slug/code conflicts (excluding current org)
    slug_conflict = Organization.query.filter(
        Organization.slug == slug, Organization.id != organization_id
    ).first()
    if slug_conflict:
        return jsonify({"error": "Organization slug already in use."}), 409

    code_conflict = Organization.query.filter(
        Organization.code == code, Organization.id != organization_id
    ).first()
    if code_conflict:
        return jsonify({"error": "Organization code already in use."}), 409

    organization.name = name
    organization.slug = slug
    organization.code = code
    organization.is_active = bool(is_active)
    db.session.commit()

    return jsonify({
        "id": organization.id,
        "name": organization.name,
        "slug": organization.slug,
        "code": organization.code,
        "is_active": organization.is_active,
    })


def _create_organization_from_request():
    data = request.get_json(silent=True) or {}
    organization_name = (data.get("name") or "").strip()
    organization_code = (data.get("code") or "").strip()
    organization_slug = (data.get("slug") or "").strip()
    admin = data.get("admin") or {}
    admin_name = (admin.get("name") or "").strip()
    admin_email = (admin.get("email") or "").strip().lower()
    admin_password = admin.get("password") or ""
    admin_role_name = (admin.get("role") or "admin").strip()

    if not organization_name:
        return jsonify({"error": "Organization name is required."}), 400
    if not organization_code:
        return jsonify({"error": "Organization code is required."}), 400
    if not admin_name:
        return jsonify({"error": "Admin name is required."}), 400
    if not admin_email:
        return jsonify({"error": "Admin email is required."}), 400
    if not admin_password:
        return jsonify({"error": "Admin password is required."}), 400

    if Organization.query.filter_by(slug=organization_code.lower()).first():
        return jsonify({"error": "Organization code already exists."}), 409
    if Organization.query.filter_by(code=organization_code).first():
        return jsonify({"error": "Organization code already exists."}), 409
    if User.query.filter_by(email=admin_email).first():
        return jsonify({"error": "Admin email already exists."}), 409

    role = Role.query.filter_by(name=admin_role_name).first()
    if not role:
        return jsonify({"error": f"Role '{admin_role_name}' not found."}), 400

    organization = Organization(
        name=organization_name,
        slug=organization_slug.lower(),
        code=organization_code,
        is_active=True,
    )
    db.session.add(organization)
    db.session.flush()

    admin_user = User(
        organization_id=organization.id,
        role_id=role.id,
        name=admin_name,
        email=admin_email,
        password_hash=generate_password_hash(admin_password),
        is_active=True,
    )
    db.session.add(admin_user)
    db.session.commit()

    return jsonify(
        {
            "organization": {
                "id": organization.id,
                "name": organization.name,
                "slug": organization.slug,
                "code": organization.code,
                "is_active": organization.is_active,
            },
            "admin": {
                "id": admin_user.id,
                "name": admin_user.name,
                "email": admin_user.email,
                "role": admin_user.role.name if admin_user.role else None,
                "organization_id": admin_user.organization_id,
            },
        }
    ), 201


def _serialize_organization_detail(organization: Organization):
    return jsonify(
        {
            "id": organization.id,
            "name": organization.name,
            "slug": organization.slug,
            "code": organization.code,
            "is_active": organization.is_active,
            "auto_next_step": bool(getattr(organization, "auto_next_step", False)),
            "allow_user_create_flows": bool(getattr(organization, "allow_user_create_flows", False)),
            "allow_user_share_flows": bool(getattr(organization, "allow_user_share_flows", False)),
            "created_at": organization.created_at.isoformat() if organization.created_at else None,
            "updated_at": organization.updated_at.isoformat() if organization.updated_at else None,
            "users": [
                {
                    "id": user.id,
                    "name": user.name,
                    "email": user.email,
                    "role": user.role.name if user.role else None,
                    "is_active": user.is_active,
                    "can_create_flows": user.can_create_flows,
                    "can_share_flows": user.can_share_flows,
                }
                for user in organization.users
            ],
            "flows": [
                {
                    "flow_id": access.flow_id,
                    "flow_name": access.flow.name if access.flow else None,
                    "flow_slug": access.flow.slug if access.flow else None,
                }
                for access in organization.flows
            ],
            "model_labels": [
                ml.to_dict() for ml in organization.model_labels
            ],
        }
    )


def _find_invitation_by_token(token: str) -> Invitation | None:
    token_hash = sha256(token.encode("utf-8")).hexdigest()
    return Invitation.query.filter_by(token_hash=token_hash, accepted_at=None).first()


@api.get("/api/invitations/validate")
def validate_invitation():
    token = (request.args.get("token") or "").strip()
    if not token:
        return jsonify({"error": "token is required"}), 400

    invitation = _find_invitation_by_token(token)
    if not invitation:
        return jsonify({"error": "Invalid or expired invitation"}), 404

    if _ensure_utc(invitation.expires_at) < _utcnow():
        return jsonify({"error": "Invitation expired"}), 410

    return jsonify(
        {
            "invitation_id": invitation.id,
            "email": invitation.email,
            "role": invitation.role.name if invitation.role else None,
            "organization_id": invitation.organization_id,
            "organization_name": invitation.organization.name if invitation.organization else None,
            "expires_at": invitation.expires_at.isoformat(),
        }
    )


@api.post("/api/invitations/accept")
def accept_invitation():
    data = request.get_json(silent=True) or {}
    token = (data.get("token") or "").strip()
    name = (data.get("name") or "").strip()
    password = data.get("password") or ""

    if not token:
        return jsonify({"error": "token is required"}), 400
    if not name:
        return jsonify({"error": "Name is required."}), 400
    if not password:
        return jsonify({"error": "Password is required."}), 400

    invitation = _find_invitation_by_token(token)
    if not invitation:
        return jsonify({"error": "Invalid or expired invitation"}), 404

    if _ensure_utc(invitation.expires_at) < _utcnow():
        return jsonify({"error": "Invitation expired"}), 410

    existing_user = User.query.filter_by(email=invitation.email).first()
    if existing_user:
        return jsonify({"error": "A user already exists for this invitation email."}), 409

    role = invitation.role
    if not role:
        return jsonify({"error": "Invitation role not found."}), 400

    user = User(
        organization_id=invitation.organization_id,
        role_id=role.id,
        name=name,
        email=invitation.email,
        password_hash=generate_password_hash(password),
        is_active=True,
    )
    invitation.accepted_at = _utcnow()
    db.session.add(user)
    db.session.commit()
    return jsonify(
        {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role.name if user.role else None,
            "organization_id": user.organization_id,
        }
    ), 201





@api.get("/api/users")
def list_users():
    current_user, error = _require_admin()
    if error:
        return error
        
    query = User.query
    role_name = current_user.role.name if current_user.role else ""
    if role_name == "admin":
        query = query.filter_by(organization_id=current_user.organization_id)

    items = [
        {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role.name if user.role else None,
            "organization_id": user.organization_id,
            "organization_name": user.organization.name if user.organization else None,
            "is_active": user.is_active,
            "status": "active" if user.is_active else "inactive",
            "can_create_flows": user.can_create_flows,
            "can_share_flows": user.can_share_flows,
            "date_joined": user.created_at.isoformat() if user.created_at else None,
        }
        for user in query.order_by(User.name.asc()).all()
    ]
    invitations = []
    if role_name in {"admin", "superadmin"}:
        inv_query = Invitation.query
        if role_name == "admin":
            inv_query = inv_query.filter_by(organization_id=current_user.organization_id)
        invitations = [
            {
                "id": invitation.id,
                "name": None,
                "email": invitation.email,
                "role": invitation.role.name if invitation.role else None,
                "organization_id": invitation.organization_id,
                "organization_name": invitation.organization.name if invitation.organization else None,
                "status": "pending",
                "date_joined": None,
                "created_at": invitation.created_at.isoformat() if invitation.created_at else None,
                "expires_at": invitation.expires_at.isoformat() if invitation.expires_at else None,
            }
            for invitation in inv_query.filter_by(accepted_at=None).order_by(Invitation.created_at.desc()).all()
        ]
    combined = sorted(
        items + invitations,
        key=lambda row: row.get("date_joined") or row.get("created_at") or "",
        reverse=True,
    )
    return jsonify({"items": combined, "count": len(combined)})


@api.post("/api/invitations")
def create_invitation():
    current_user, error = _require_admin()
    if error:
        return error

    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    invite_role_name = (data.get("role") or "member").strip()
    
    if current_user.role.name == "admin" and invite_role_name == "superadmin":
        return jsonify({"error": "Forbidden: Cannot invite superadmin"}), 403
    organization_id = current_user.organization_id

    if not organization_id:
        return jsonify({"error": "Organization not found."}), 400
    if not email:
        return jsonify({"error": "Email is required."}), 400

    if invite_role_name == "user":
        invite_role_name = "member"

    role = Role.query.filter_by(name=invite_role_name).first()
    if not role:
        return jsonify({"error": f"Role '{invite_role_name}' not found."}), 400

    existing_user = User.query.filter_by(email=email).first()
    if existing_user and existing_user.organization_id == organization_id:
        return jsonify({"error": "User already exists in this organization."}), 409

    pending = Invitation.query.filter_by(
        organization_id=organization_id,
        email=email,
        accepted_at=None,
    ).first()
    if pending:
        token = uuid4().hex
        pending.token_hash = sha256(token.encode("utf-8")).hexdigest()
        pending.expires_at = _utcnow() + timedelta(days=7)
        db.session.commit()
        try:
            send_invitation_email(
                to_email=pending.email,
                to_name=pending.email,
                registration_link=_build_invitation_link(token),
            )
        except Exception as e:
            print("========== EMAIL ERROR ==========")
            print("Error:", str(e))
            print("=================================")
        return jsonify({
            "ok": True,
            "message": "Pending invitation already existed. A fresh invitation was issued.",
            "invitation_id": pending.id,
            "registration_link": _build_invitation_link(token),
        }), 200

    token = uuid4().hex
    invitation = Invitation(
        organization_id=organization_id,
        created_by=current_user.id,
        email=email,
        role_id=role.id,
        token_hash=sha256(token.encode("utf-8")).hexdigest(),
        expires_at=_utcnow() + timedelta(days=7),
    )
    db.session.add(invitation)
    db.session.commit()
    try:
        send_invitation_email(
            to_email=invitation.email,
            to_name=current_user.name,
            registration_link=_build_invitation_link(token),
        )
    except Exception as e:
        print("========== EMAIL ERROR ==========")
        print("Error:", str(e))
        print("=================================")
    return jsonify({
        "ok": True,
        "message": "Invitation created.",
        "invitation_id": invitation.id,
        "registration_link": _build_invitation_link(token),
    }), 201


@api.post("/api/invitations/<invitation_id>/resend")
def resend_invitation(invitation_id: str):
    current_user, error = _require_admin()
    if error:
        return error
    invitation = Invitation.query.get_or_404(invitation_id)
    if current_user.role.name == "admin" and invitation.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden"}), 403
    token = uuid4().hex
    invitation.token_hash = sha256(token.encode("utf-8")).hexdigest()
    invitation.expires_at = _utcnow() + timedelta(days=7)
    db.session.commit()
    try:
        send_invitation_email(
            to_email=invitation.email,
            to_name=invitation.creator.name if invitation.creator else invitation.email,
            registration_link=_build_invitation_link(token),
        )
    except Exception as e:
        print("========== EMAIL ERROR ==========")
        print("Error:", str(e))
        print("=================================")
    return jsonify({
        "ok": True,
        "registration_link": _build_invitation_link(token),
    })


@api.delete("/api/invitations/<invitation_id>")
def cancel_invitation(invitation_id: str):
    current_user, error = _require_admin()
    if error:
        return error
    invitation = Invitation.query.get_or_404(invitation_id)
    if current_user.role.name == "admin" and invitation.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden"}), 403
    db.session.delete(invitation)
    db.session.commit()
    return jsonify({"ok": True})


@api.put("/api/users/<user_id>")
def update_user(user_id: str):
    current_user, error = _require_admin()
    if error:
        return error
    target = User.query.get_or_404(user_id)
    if current_user.role.name == "admin" and target.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden"}), 403

    data = request.get_json(silent=True) or {}
    name = (data.get("name") or target.name).strip()
    new_role_name = (data.get("role") or (target.role.name if target.role else "member")).strip()
    if new_role_name == "user":
        new_role_name = "member"
        
    if current_user.role.name == "admin" and new_role_name == "superadmin":
        return jsonify({"error": "Forbidden: Cannot assign superadmin role"}), 403
    new_role = Role.query.filter_by(name=new_role_name).first()
    if not new_role:
        return jsonify({"error": f"Role '{new_role_name}' not found."}), 400

    # Determine new is_active status if passed
    new_is_active = target.is_active
    if "status" in data:
        status_val = str(data["status"]).strip().lower()
        if status_val == "active":
            new_is_active = True
        elif status_val in ("inactive", "deactivated"):
            new_is_active = False
    elif "is_active" in data:
        new_is_active = bool(data["is_active"])

    active_admins = User.query.join(Role).filter(
        User.organization_id == target.organization_id,
        User.is_active.is_(True),
        Role.name == "admin",
    ).count()
    target_is_only_admin = target.role and target.role.name == "admin" and active_admins <= 1
    if target_is_only_admin and (new_role.name != "admin" or not new_is_active):
        return jsonify({"error": "Cannot deactivate or change the only remaining administrator."}), 400

    if current_user.id == target.id and not new_is_active:
        return jsonify({"error": "Cannot deactivate your own account."}), 400

    target.name = name
    target.role_id = new_role.id
    target.is_active = new_is_active
    if "can_create_flows" in data:
        target.can_create_flows = bool(data["can_create_flows"]) if data["can_create_flows"] is not None else None
    if "can_share_flows" in data:
        target.can_share_flows = bool(data["can_share_flows"]) if data["can_share_flows"] is not None else None
    db.session.commit()
    return jsonify({
        "id": target.id,
        "name": target.name,
        "email": target.email,
        "role": target.role.name if target.role else None,
        "is_active": target.is_active,
        "status": "active" if target.is_active else "inactive",
        "can_create_flows": target.can_create_flows,
        "can_share_flows": target.can_share_flows,
    })


@api.delete("/api/users/<user_id>")
def deactivate_user(user_id: str):
    current_user, error = _require_admin()
    if error:
        return error
    target = User.query.get_or_404(user_id)
    if current_user.role.name == "admin" and target.organization_id != current_user.organization_id:
        return jsonify({"error": "Forbidden"}), 403

    active_admins = User.query.join(Role).filter(
        User.organization_id == target.organization_id,
        User.is_active.is_(True),
        Role.name == "admin",
    ).count()
    if target.role and target.role.name == "admin" and active_admins <= 1:
        return jsonify({"error": "Cannot delete the only remaining administrator."}), 400

    target.is_active = False
    db.session.commit()
    return jsonify({"ok": True})


@api.get("/api/settings")
def settings():
    user = _get_current_user()
    if not user:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify(
        {
            "item": {
                "id": user.id,
                "name": user.name,
                "email": user.email,
                "role": user.role.name if user.role else None,
                "organization_id": user.organization_id,
                "organization_name": user.organization.name if user.organization else None,
                "is_active": user.is_active,
            }
        }
    )


# --- Saved Results Endpoints ---

@api.get("/api/saved-results")
def api_list_saved_results():
    current_user, error = _require_auth()
    if error:
        return error
    source_type = request.args.get("source_type")
    search = request.args.get("search")

    items = list_saved_results(current_user, source_type=source_type, search=search)
    return jsonify({
        "items": items,
        "count": len(items),
        "config": {
            "auto_save": current_app.config.get("SAVED_RESULTS_AUTO_SAVE", True),
            "org_admin_access": current_app.config.get("SAVED_RESULTS_ORG_ADMIN_ACCESS", True),
        }
    })


@api.post("/api/saved-results")
def api_create_saved_result():
    current_user, error = _require_auth()
    if error:
        return error
    payload = request.get_json(silent=True) or {}
    source_type = payload.get("source_type", "form")
    source_id = payload.get("source_id", "manual")
    source_name = payload.get("source_name", "Saved Output")
    input_summary = payload.get("input_summary")
    output_text = payload.get("output_text")
    output_json = payload.get("output_json")

    if not output_text and not output_json:
        return jsonify({"error": "output_text or output_json is required."}), 400

    saved = save_execution_result(
        user_id=str(current_user.id),
        organization_id=str(current_user.organization_id) if current_user.organization_id else None,
        source_type=source_type,
        source_id=source_id,
        source_name=source_name,
        input_summary=input_summary,
        output_text=output_text or "",
        output_json=output_json,
    )
    return jsonify(saved.to_dict()), 201


@api.get("/api/saved-results/<result_id>")
def api_get_saved_result(result_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    result = get_saved_result_by_id(result_id, current_user)
    if not result:
        return jsonify({"error": "Saved result not found or access denied."}), 404
    return jsonify(result.to_dict())


@api.delete("/api/saved-results/<result_id>")
def api_delete_saved_result(result_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    success = delete_saved_result(result_id, current_user)
    if not success:
        return jsonify({"error": "Saved result not found or access denied."}), 404
    return jsonify({"ok": True})


@api.post("/api/saved-results/<result_id>/share")
def api_share_saved_result(result_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    result = share_saved_result(result_id, current_user)
    if not result:
        return jsonify({"error": "Saved result not found or access denied."}), 404
    return jsonify(result.to_dict())


@api.post("/api/saved-results/<result_id>/unshare")
@api.delete("/api/saved-results/<result_id>/share")
def api_unshare_saved_result(result_id: str):
    current_user, error = _require_auth()
    if error:
        return error
    result = unshare_saved_result(result_id, current_user)
    if not result:
        return jsonify({"error": "Saved result not found or access denied."}), 404
    return jsonify(result.to_dict())


@api.get("/api/shared/results/<share_token>")
def api_get_public_shared_result(share_token: str):
    result = get_shared_result_by_token(share_token)
    if not result:
        return jsonify({"error": "Shared result not found or sharing has been disabled."}), 404
    return jsonify({
        "id": result.id,
        "share_token": result.share_token,
        "source_type": result.source_type,
        "source_id": result.source_id,
        "source_name": result.source_name,
        "input_summary": result.to_dict().get("input_summary"),
        "output_text": result.output_text,
        "output_json": result.to_dict().get("output_json"),
        "shared_at": result.shared_at.isoformat() + "Z" if result.shared_at else None,
        "created_at": result.created_at.isoformat() + "Z" if result.created_at else None,
        "user_name": result.user.name if result.user else "Anonymous",
        "organization_name": result.organization.name if result.organization else None,
    })


# Backward-compatible alias
@api.get("/api/profile")
def profile():
    return settings()



@api.get("/api/admin/manage-flows")
def manage_flows():
    items = [
        {
            "organization_id": access.organization_id,
            "organization_name": access.organization.name if access.organization else None,
            "flow_id": access.flow_id,
            "flow_name": access.flow.name if access.flow else None,
        }
        for access in OrganizationFlowAccess.query.all()
    ]
    return jsonify({"items": items, "count": len(items)})
