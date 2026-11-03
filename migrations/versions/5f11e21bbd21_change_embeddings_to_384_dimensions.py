"""change embeddings to 384 dimensions

Revision ID: 5f11e21bbd21
Revises: 5072f5234324
Create Date: 2026-10-24 22:31:53.933709

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '5f11e21bbd21'
down_revision: Union[str, Sequence[str], None] = '5072f5234324'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    """Change embedding dimensions and clear incompatible old vectors."""
    op.execute(
        "UPDATE document_chunks SET embedding = NULL"
    )
    op.execute(
        """
        ALTER TABLE document_chunks
        ALTER COLUMN embedding TYPE vector(384)
        USING NULL::vector(384)
        """
    )


def downgrade() -> None:
    """Restore the old vector dimension with empty embeddings."""
    op.execute(
        """
        ALTER TABLE document_chunks
        ALTER COLUMN embedding TYPE vector(1536)
        USING NULL::vector(1536)
        """
    )
