"""add creator ownership to forms

Revision ID: d5e9f2b8c013
Revises: c4d8e1a7b902
Create Date: 2026-11-30

"""
from alembic import op
import sqlalchemy as sa


revision = "d5e9f2b8c013"
down_revision = "c4d8e1a7b902"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("forms", schema=None) as batch_op:
        batch_op.add_column(sa.Column("created_by_user_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_forms_created_by_user_id",
            "users",
            ["created_by_user_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_index("ix_forms_created_by_user_id", ["created_by_user_id"], unique=False)


def downgrade():
    with op.batch_alter_table("forms", schema=None) as batch_op:
        batch_op.drop_index("ix_forms_created_by_user_id")
        batch_op.drop_constraint("fk_forms_created_by_user_id", type_="foreignkey")
        batch_op.drop_column("created_by_user_id")
