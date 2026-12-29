"""chunk_metadata server default

Revision ID: b7c4d2e91a03
Revises: 5a656434388a
Create Date: 2026-09-30

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'b7c4d2e91a03'
down_revision: Union[str, Sequence[str], None] = '5a656434388a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        'chunks',
        'chunk_metadata',
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        server_default='{}',
        nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        'chunks',
        'chunk_metadata',
        existing_type=postgresql.JSONB(astext_type=sa.Text()),
        server_default=None,
        nullable=False,
    )
