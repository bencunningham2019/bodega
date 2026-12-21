"""initial catalog schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-20
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_table(
        "skus",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("off_code", sa.String(length=64), nullable=False),
        sa.Column("brand", sa.String(length=255)),
        sa.Column("product_name", sa.String(length=512)),
        sa.Column("quantity", sa.String(length=128)),
        sa.Column("categories", sa.Text()),
        sa.Column("image_front_url", sa.Text()),
        sa.Column("nutriments", sa.JSON()),
        sa.Column("search_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("source", sa.String(length=32), nullable=False, server_default="dump"),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_skus_off_code", "skus", ["off_code"], unique=True)

    op.create_table(
        "sku_aliases",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("sku_id", sa.Integer(), sa.ForeignKey("skus.id"), nullable=False),
        sa.Column("alias", sa.String(length=512), nullable=False),
    )
    op.create_index("ix_sku_aliases_sku_id", "sku_aliases", ["sku_id"])
    op.create_index("ix_sku_aliases_alias", "sku_aliases", ["alias"])

    op.create_table(
        "scans",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("photo_path", sa.Text()),
        sa.Column("photo_hash", sa.String(length=64)),
        sa.Column("quality", sa.JSON()),
        sa.Column("route_tier", sa.String(length=32)),
        sa.Column("model", sa.String(length=64)),
        sa.Column("reasoning_effort", sa.String(length=32)),
        sa.Column("usage", sa.JSON()),
        sa.Column("created_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_scans_photo_hash", "scans", ["photo_hash"])

    op.create_table(
        "sightings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("scan_id", sa.Integer(), sa.ForeignKey("scans.id"), nullable=False),
        sa.Column("brand", sa.String(length=255)),
        sa.Column("product_name", sa.String(length=512)),
        sa.Column("variant", sa.String(length=255)),
        sa.Column("size", sa.String(length=128)),
        sa.Column("confidence", sa.Float()),
        sa.Column("sku_id", sa.Integer(), sa.ForeignKey("skus.id")),
        sa.Column("match_score", sa.Float()),
        sa.Column("match_status", sa.String(length=32), nullable=False, server_default="unmatched"),
    )
    op.create_index("ix_sightings_scan_id", "sightings", ["scan_id"])

    if bind.dialect.name == "postgresql":
        op.execute(
            "CREATE INDEX IF NOT EXISTS skus_search_text_trgm ON skus USING gin (search_text gin_trgm_ops)"
        )


def downgrade() -> None:
    op.drop_table("sightings")
    op.drop_table("scans")
    op.drop_table("sku_aliases")
    op.drop_table("skus")
