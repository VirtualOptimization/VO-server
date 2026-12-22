"""모델이 없는 침대·수납가구에 기본 모델을 채우는 규칙."""
import asyncio
import json
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.api.v1.endpoints import rooms, rooms_common
from shared.models import Room, User, Version

BED = "Bed/bed_pillow.rooms.usdc"
DRESSER = "Storage/Dresser/dresser_closed.rooms.usdc"
SHELF = "Storage/Shelf/shelf_vertical.rooms.usdc"
UPLOADED = {
    "asset/Bed/bed_pillow.rooms.glb", "asset/Bed/bed_pillow.rooms.usdz",
    "asset/Storage/Dresser/dresser_closed.rooms.glb", "asset/Storage/Dresser/dresser_closed.rooms.usdz",
    "asset/Storage/Shelf/shelf_vertical.rooms.glb", "asset/Storage/Shelf/shelf_vertical.rooms.usdz",
}


@pytest.fixture
def s3(monkeypatch):
    keys = set(UPLOADED)
    head = AsyncMock(side_effect=lambda key: {"ContentLength": 1} if key in keys else None)
    for module in (rooms, rooms_common):
        monkeypatch.setattr(module, "head_object", head)
        monkeypatch.setattr(module, "generate_presigned_url", lambda key: f"signed:{key}")
    return keys


def fill(*objects):
    glb, usdz = {}, {}
    asyncio.run(rooms_common._fill_default_models(list(objects), glb, usdz))
    return glb, usdz


def test_bed_and_storage_without_a_model_get_the_default(s3):
    bed, storage = {"category": "bed", "model_key": None}, {"category": "Storage"}
    glb, usdz = fill(bed, storage)
    assert (bed["model_key"], storage["model_key"]) == (BED, DRESSER)
    assert (bed["modelFileName"], storage["modelFileName"]) == ("bed_pillow.rooms.usdc", "dresser_closed.rooms.usdc")
    assert usdz == {BED: "signed:asset/Bed/bed_pillow.rooms.usdz",
                    DRESSER: "signed:asset/Storage/Dresser/dresser_closed.rooms.usdz"}
    assert set(glb) == {BED, DRESSER}


def test_other_models_and_categories_are_left_alone(s3):
    objects = [{"category": "storage", "model_key": SHELF}, {"category": "bed", "model_key": "my-own-bed"},
               {"category": "refrigerator", "model_key": None}, {"model_key": None}]
    before = [dict(o) for o in objects]
    assert fill(*objects) == ({}, {}) and objects == before


@pytest.mark.parametrize("saved", [BED, "bed_pillow.rooms.usdc", "Bed/bed_pillow/bed_pillow.rooms.usdc"])
def test_default_saved_back_by_the_app_still_gets_urls(s3, saved):
    bed = {"category": "bed", "model_key": saved}
    _, usdz = fill(bed)
    assert bed["model_key"] == BED and BED in usdz


def test_nothing_changes_until_the_file_is_uploaded(s3):
    s3.clear()
    bed = {"category": "bed", "model_key": None}
    assert fill(bed) == ({}, {}) and bed == {"category": "bed", "model_key": None}


def test_version_detail_fills_both_lists_of_an_already_saved_room(s3, monkeypatch):
    raw = "o/scans/1/origin"
    ios, unity = f"{raw}/room_data.json", f"{raw}/room_data.unity.json"
    s3.update({ios, unity})
    layout = {"objects": [
        {"identifier": "bed-1", "category": "bed"},
        {"identifier": "dresser-1", "category": "storage", "modelFileName": None},
        {"identifier": "shelf-1", "category": "storage", "modelFileName": "shelf_vertical.rooms.usdc"},
    ]}
    client = MagicMock()
    client.get_object.side_effect = lambda **_: {"Body": BytesIO(json.dumps(layout).encode())}
    monkeypatch.setattr(rooms, "get_s3_client", lambda: client)
    monkeypatch.setattr(rooms, "backfill_layout_colors", AsyncMock())
    monkeypatch.setattr(rooms, "_resolve_prefixes", AsyncMock(return_value=(raw, "")))
    monkeypatch.setattr(rooms_common, "get_json", AsyncMock(return_value=layout))
    monkeypatch.setattr(rooms, "generate_presigned_url_for_uri", lambda uri: uri)
    db = MagicMock()
    db.query.return_value.filter.return_value.all.return_value = []
    monkeypatch.setattr(rooms.settings, "s3_bucket_name", "test")
    version = Version(id=1, room_id=1, version_type="ORIGINAL", version_no=1, status="READY",
                      s3_json_url=f"s3://test/{ios}")
    version.room = Room(id=1, user=User(id=1, login_id="o", password_hash="x"))

    result = asyncio.run(rooms.build_version_detail(db, version))

    for objects in (result.ios_objects, result.objects):
        assert {o["identifier"]: o["model_key"] for o in objects} == {
            "bed-1": BED, "dresser-1": DRESSER, "shelf-1": SHELF}
        assert all(o["usdz_url"] and o["glb_url"] for o in objects)
    assert set(result.model_usdz_urls) == {BED, DRESSER, SHELF}


def test_preview_before_saving_uses_the_same_defaults(s3):
    app = FastAPI()
    app.include_router(rooms.router, prefix="/rooms")
    items = [("bed", "bed", None), ("no-name", "storage", ""), ("shelf", "storage", "shelf_vertical.rooms.usdc"),
             ("missing", "storage", "not_uploaded.rooms.usdc"), ("fridge", "refrigerator", None)]
    objects = [{"identifier": i, "category": c, "model_file_name": m} for i, c, m in items]
    objects.append({"identifier": "omitted", "category": "storage"})

    response = TestClient(app).post("/rooms/catalog/resolve", json={"objects": objects})

    assert response.status_code == 200
    dresser = "signed:asset/Storage/Dresser/dresser_closed.rooms.usdz"
    assert {r["identifier"]: r["usdz_url"] for r in response.json()["results"]} == {
        "bed": "signed:asset/Bed/bed_pillow.rooms.usdz", "no-name": dresser, "omitted": dresser,
        "shelf": "signed:asset/Storage/Shelf/shelf_vertical.rooms.usdz", "missing": None, "fridge": None}
