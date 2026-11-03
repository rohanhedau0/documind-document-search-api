
from sqlalchemy import create_engine, text

from app.config import settings

engine = create_engine(
    settings.database_url,
    connect_args={"connect_timeout": 10},
)

try:
    with engine.connect() as connection:
        result = connection.execute(
            text(
                "SELECT extname, extversion "
                "FROM pg_extension "
                "WHERE extname = 'vector'"
            )
        ).all()

        if result:
            print("pgvector is enabled:", result)
        else:
            print("pgvector is NOT enabled yet.")
finally:
    engine.dispose()
