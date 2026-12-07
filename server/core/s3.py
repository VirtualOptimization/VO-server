import asyncio
import json
from functools import lru_cache
from urllib.parse import quote

from botocore.exceptions import ClientError

from server.core.config import settings


@lru_cache(maxsize=1)
def get_s3_client():
    import boto3
    from botocore.config import Config

    # Virtual addressing keeps presigned URLs on the regional host. The default
    # global host (bucket.s3.amazonaws.com) fails for new non-us-east-1 buckets.
    client_kwargs = {
        "region_name": settings.aws_region,
        "config": Config(s3={"addressing_style": "virtual"}),
    }
    if settings.aws_access_key_id and settings.aws_secret_access_key:
        client_kwargs.update(
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
        )
    return boto3.client("s3", **client_kwargs)


def build_s3_uri(key: str) -> str:
    return f"s3://{settings.s3_bucket_name}/{key}"


def parse_s3_uri(uri: str | None) -> tuple[str, str] | None:
    """Return (bucket, key) for s3://bucket/key values."""
    if not uri or not uri.startswith("s3://"):
        return None

    value = uri.removeprefix("s3://")
    if "/" not in value:
        return None

    bucket, key = value.split("/", 1)
    if not bucket or not key:
        return None
    return bucket, key


def generate_presigned_url_for_uri(uri: str | None, expires_in: int = 3600) -> str | None:
    """Presign s3:// URIs and pass through already-public URLs."""
    if not uri:
        return None

    parsed = parse_s3_uri(uri)
    if parsed is None:
        return uri

    bucket, key = parsed
    return get_s3_client().generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expires_in,
    )


async def upload_json(key: str, data: dict) -> str:
    """JSON 데이터를 S3에 업로드하고 s3 URI를 반환한다."""
    if not settings.s3_bucket_name:
        raise ValueError("S3_BUCKET_NAME is not configured")

    body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    await asyncio.to_thread(
        get_s3_client().put_object,
        Bucket=settings.s3_bucket_name,
        Key=key,
        Body=body,
        ContentType="application/json",
    )

    return build_s3_uri(key)


async def upload_bytes(key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
    """바이너리 파일을 S3에 업로드하고 s3 URI를 반환한다."""
    if not settings.s3_bucket_name:
        raise ValueError("S3_BUCKET_NAME is not configured")

    await asyncio.to_thread(
        get_s3_client().put_object,
        Bucket=settings.s3_bucket_name,
        Key=key,
        Body=data,
        ContentType=content_type,
    )

    return build_s3_uri(key)


async def copy_object(source_key: str, target_key: str) -> str:
    """같은 버킷 안에서 S3 객체를 복사하고 target s3 URI를 반환한다."""
    if not settings.s3_bucket_name:
        raise ValueError("S3_BUCKET_NAME is not configured")

    await asyncio.to_thread(
        get_s3_client().copy_object,
        Bucket=settings.s3_bucket_name,
        CopySource={"Bucket": settings.s3_bucket_name, "Key": source_key},
        Key=target_key,
    )

    return build_s3_uri(target_key)


async def head_object(key: str) -> dict | None:
    """S3 객체 메타데이터를 반환한다. 없으면 None."""
    try:
        response = await asyncio.to_thread(
            get_s3_client().head_object,
            Bucket=settings.s3_bucket_name,
            Key=key,
        )
        return response
    except ClientError:
        return None
    except Exception:
        return None


def delete_objects(keys: list[str]) -> None:
    """S3 객체 여러 개를 한 번에 삭제한다."""
    if not keys:
        return
    client = get_s3_client()
    # S3 DeleteObjects는 한 번에 1000개까지만 받는다.
    for start in range(0, len(keys), 1000):
        response = client.delete_objects(
            Bucket=settings.s3_bucket_name,
            Delete={"Objects": [{"Key": k} for k in keys[start:start + 1000]]},
        )
        errors = response.get("Errors") or []
        if errors:
            raise RuntimeError(f"S3 객체 {len(errors)}개를 삭제하지 못했습니다: {errors[0].get('Key')}")


def list_keys(prefix: str) -> list[str]:
    """S3 prefix 하위의 모든 객체 key 목록을 반환한다 (1000개가 넘어도 끝까지)."""
    paginator = get_s3_client().get_paginator("list_objects_v2")
    return [
        obj["Key"]
        for page in paginator.paginate(Bucket=settings.s3_bucket_name, Prefix=prefix)
        for obj in page.get("Contents", [])
    ]


def generate_presigned_url(key: str, expires_in: int = 3600, download_name: str | None = None) -> str:
    """S3 객체의 Presigned URL을 반환한다. download_name 을 주면 그 이름으로 내려받게 한다."""
    params = {"Bucket": settings.s3_bucket_name, "Key": key}
    if download_name:
        params["ResponseContentDisposition"] = f"attachment; filename*=UTF-8''{quote(download_name)}"
    return get_s3_client().generate_presigned_url("get_object", Params=params, ExpiresIn=expires_in)


async def get_json(key: str) -> dict:
    """S3에서 JSON 파일을 읽어 dict로 반환한다."""
    response = await asyncio.to_thread(
        get_s3_client().get_object,
        Bucket=settings.s3_bucket_name,
        Key=key,
    )
    body = await asyncio.to_thread(response["Body"].read)
    return json.loads(body.decode("utf-8"))


async def generate_presigned_put_url(key: str, content_type: str) -> str:
    if not settings.s3_bucket_name:
        raise ValueError("S3_BUCKET_NAME is not configured")

    return await asyncio.to_thread(
        get_s3_client().generate_presigned_url,
        "put_object",
        Params={
            "Bucket": settings.s3_bucket_name,
            "Key": key,
            "ContentType": content_type,
        },
        ExpiresIn=settings.s3_presigned_expiration_seconds,
    )


async def object_exists(key: str) -> bool:
    if not settings.s3_bucket_name:
        raise ValueError("S3_BUCKET_NAME is not configured")

    try:
        await asyncio.to_thread(
            get_s3_client().head_object,
            Bucket=settings.s3_bucket_name,
            Key=key,
        )
        return True
    except ClientError as exc:
        error_code = exc.response.get("Error", {}).get("Code")
        if error_code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise
