"""add creator ownership to flows

Revision ID: c4d8e1a7b902
Revises: 2b3c4d5e6f7a
Create Date: 2026-11-29

"""
from alembic import op
import sqlalchemy as sa


revision = "c4d8e1a7b902"
down_revision = "2b3c4d5e6f7a"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("flows", schema=None) as batch_op:
        batch_op.add_column(sa.Column("created_by_user_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_flows_created_by_user_id",
            "users",
            ["created_by_user_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_index("ix_flows_created_by_user_id", ["created_by_user_id"], unique=False)


def downgrade():
    with op.batch_alter_table("flows", schema=None) as batch_op:
        batch_op.drop_index("ix_flows_created_by_user_id")
        batch_op.drop_constraint("fk_flows_created_by_user_id", type_="foreignkey")
        batch_op.drop_column("created_by_user_id")
