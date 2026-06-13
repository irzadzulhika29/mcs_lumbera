import logging

import requests

from .config import settings

logger = logging.getLogger("mcs_api")


def build_callback_url() -> str:
    if settings.callback_url:
        return settings.callback_url
    if settings.base_url:
        return f"{settings.base_url}/internal/mcs/callback"
    return ""


def send_mcs_callback(payload: dict) -> dict:
    callback_url = build_callback_url()
    if not callback_url:
        return {"sent": False, "reason": "MCS_CALLBACK_URL or MCS_BASE_URL is not configured"}

    headers = {"Content-Type": "application/json"}
    if settings.callback_token:
        headers["Authorization"] = f"Bearer {settings.callback_token}"

    try:
        response = requests.patch(
            callback_url,
            headers=headers,
            json=payload,
            timeout=settings.callback_timeout_seconds,
        )
    except requests.RequestException as exc:
        logger.exception("Failed to send MCS callback")
        return {"sent": False, "reason": str(exc), "url": callback_url}

    try:
        response_body = response.json()
    except ValueError:
        response_body = response.text

    if response.ok:
        return {
            "sent": True,
            "status_code": response.status_code,
            "response": response_body,
            "url": callback_url,
        }

    logger.error(
        "MCS callback rejected with status %s: %s",
        response.status_code,
        response_body,
    )
    return {
        "sent": False,
        "status_code": response.status_code,
        "response": response_body,
        "url": callback_url,
    }
