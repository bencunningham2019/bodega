import os
from datetime import datetime, timezone
from typing import Any, Optional

from dotenv import load_dotenv
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from sqlalchemy.types import JSON

load_dotenv()

_ENGINES: dict[str, Any] = {}
_SESSION_FACTORIES: dict[str, Any] = {}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Sku(Base):
    __tablename__ = "skus"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    off_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    brand: Mapped[Optional[str]] = mapped_column(String(255))
    product_name: Mapped[Optional[str]] = mapped_column(String(512))
    quantity: Mapped[Optional[str]] = mapped_column(String(128))
    categories: Mapped[Optional[str]] = mapped_column(Text)
    image_front_url: Mapped[Optional[str]] = mapped_column(Text)
    nutriments: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON().with_variant(JSONB, "postgresql"))
    search_text: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(32), default="dump")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SkuAlias(Base):
    __tablename__ = "sku_aliases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sku_id: Mapped[int] = mapped_column(ForeignKey("skus.id"), index=True)
    alias: Mapped[str] = mapped_column(String(512), index=True)
    sku: Mapped[Sku] = relationship()


class Scan(Base):
    __tablename__ = "scans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    photo_path: Mapped[Optional[str]] = mapped_column(Text)
    photo_hash: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    quality: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON().with_variant(JSONB, "postgresql"))
    route_tier: Mapped[Optional[str]] = mapped_column(String(32))
    model: Mapped[Optional[str]] = mapped_column(String(64))
    reasoning_effort: Mapped[Optional[str]] = mapped_column(String(32))
    usage: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON().with_variant(JSONB, "postgresql"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    sightings: Mapped[list["Sighting"]] = relationship(back_populates="scan")


class Sighting(Base):
    __tablename__ = "sightings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), index=True)
    brand: Mapped[Optional[str]] = mapped_column(String(255))
    product_name: Mapped[Optional[str]] = mapped_column(String(512))
    variant: Mapped[Optional[str]] = mapped_column(String(255))
    size: Mapped[Optional[str]] = mapped_column(String(128))
    confidence: Mapped[Optional[float]] = mapped_column(Float)
    sku_id: Mapped[Optional[int]] = mapped_column(ForeignKey("skus.id"))
    match_score: Mapped[Optional[float]] = mapped_column(Float)
    match_status: Mapped[str] = mapped_column(String(32), default="unmatched")
    scan: Mapped[Scan] = relationship(back_populates="sightings")


def database_url(*, migrations: bool = False) -> Optional[str]:
    if migrations:
        return os.getenv("DATABASE_URL_UNPOOLED") or os.getenv("DATABASE_URL")
    return os.getenv("DATABASE_URL")


def make_engine(url: Optional[str] = None):
    resolved = url or database_url()
    if not resolved:
        raise RuntimeError("DATABASE_URL is not set")
    engine = _ENGINES.get(resolved)
    if engine is None:
        connect_args = {}
        if resolved.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        engine = create_engine(resolved, pool_pre_ping=True, connect_args=connect_args)
        _ENGINES[resolved] = engine
    return engine


def make_session_factory(url: Optional[str] = None):
    resolved = url or database_url()
    if not resolved:
        raise RuntimeError("DATABASE_URL is not set")
    factory = _SESSION_FACTORIES.get(resolved)
    if factory is None:
        factory = sessionmaker(bind=make_engine(resolved), expire_on_commit=False)
        _SESSION_FACTORIES[resolved] = factory
    return factory


def init_db(url: Optional[str] = None) -> None:
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS skus_search_text_trgm "
                    "ON skus USING gin (search_text gin_trgm_ops)"
                )
            )
