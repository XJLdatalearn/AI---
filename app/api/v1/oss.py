import alibabacloud_oss_v2 as oss
from fastapi import APIRouter
from datetime import timedelta

from app.core.config import settings

router = APIRouter()

# 使用配置中的凭证创建 OSS 客户端
credentials_provider = oss.credentials.StaticCredentialsProvider(
    access_key_id=settings.OSS_ACCESS_KEY_ID,
    access_key_secret=settings.OSS_ACCESS_KEY_SECRET
)

cfg = oss.config.load_default()
cfg.credentials_provider = credentials_provider
cfg.region = settings.OSS_REGION

client = oss.Client(cfg)


@router.get("/oss/presign")
def get_presign_url(filename: str):
    """
    获取 OSS 预签名上传 URL

    - filename: 上传文件名（含扩展名）
    - 返回: uploadUrl（上传用）、contentType、accessUrl（访问用）
    """
    content_type_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp",
    }
    ext = filename.split(".")[-1].lower() if "." in filename else "jpg"
    content_type = content_type_map.get(ext, "application/octet-stream")

    pre_result = client.presign(oss.PutObjectRequest(
        bucket=settings.OSS_BUCKET,
        key=filename,
        content_type=content_type,
    ), expires=timedelta(seconds=3600))

    return {
        "uploadUrl": pre_result.url.strip('"'),
        "contentType": content_type,
        "accessUrl": f"https://{settings.OSS_BUCKET}.{settings.OSS_ENDPOINT}/{filename}"
    }
