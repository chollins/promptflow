from __future__ import annotations

from extensions import db
from .base import TimestampMixin, UUIDMixin


class Flow(db.Model, UUIDMixin, TimestampMixin):
    __tablename__ = "flows"

    name = db.Column(
        db.String(255),
        nullable=False,
    )

    slug = db.Column(
        db.String(150),
        nullable=False,
        unique=True,
    )

    description = db.Column(
        db.Text,
        nullable=True,
    )

    content_json = db.Column(
        db.Text,
        nullable=True,
    )

    file_path = db.Column(
        db.String(500),
        nullable=False,
    )

    is_active = db.Column(
        db.Boolean,
        nullable=False,
        default=True,
    )

    organization_id = db.Column(
        db.String(36),
        db.ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=True,
    )

    created_by_user_id = db.Column(
        db.String(36),
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    auto_next_step = db.Column(
        db.Boolean,
        nullable=True,
        default=None,
    )

    model_configuration = db.Column(
        db.JSON,
        nullable=True,
    )

    form_steps = db.relationship(
        "FlowFormStep",
        back_populates="flow",
        cascade="all, delete-orphan",
        order_by="FlowFormStep.step_number",
    )

    organizations = db.relationship(
        "OrganizationFlowAccess",
        back_populates="flow",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
