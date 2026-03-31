import logging
import time
from typing import Optional

import requests
from requests.auth import HTTPBasicAuth
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

logger = logging.getLogger(__name__)


class JiraRateLimitError(Exception):
    pass


def extract_text_from_adf(node: Optional[dict | str]) -> str:
    """Recursively extract plain text from Atlassian Document Format or return str as-is."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node.strip()
    if not isinstance(node, dict):
        return ""

    parts: list[str] = []
    if node.get("type") == "text":
        parts.append(node.get("text", ""))
    if node.get("type") == "hardBreak":
        parts.append(" ")
    for child in node.get("content", []):
        parts.append(extract_text_from_adf(child))
    return " ".join(p for p in parts if p).strip()


class JiraClient:
    def __init__(self, base_url: str, email: str, api_token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.auth = HTTPBasicAuth(email, api_token)
        self._session.headers.update(
            {"Accept": "application/json", "Content-Type": "application/json"}
        )

    @retry(
        retry=retry_if_exception_type(JiraRateLimitError),
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=1, min=2, max=120),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _request(self, method: str, endpoint: str, **kwargs) -> dict:
        url = f"{self.base_url}/rest/api/3/{endpoint.lstrip('/')}"
        response = self._session.request(method, url, timeout=30, **kwargs)
        if response.status_code == 429:
            retry_after = int(response.headers.get("Retry-After", 60))
            time.sleep(retry_after)
            raise JiraRateLimitError("HTTP 429")
        response.raise_for_status()
        return response.json() if response.content else {}

    def get_issue(self, issue_key: str) -> dict:
        return self._request("GET", f"issue/{issue_key}")

    def search_issues(
        self,
        jql: str,
        fields: Optional[list[str]] = None,
        max_results: int = 100,
        next_page_token: Optional[str] = None,
    ) -> dict:
        # GET /rest/api/3/search was removed (410).
        # POST /rest/api/3/search/jql uses cursor-based pagination via nextPageToken.
        body: dict = {"jql": jql, "maxResults": max_results}
        if fields:
            body["fields"] = fields
        if next_page_token:
            body["nextPageToken"] = next_page_token
        return self._request("POST", "search/jql", json=body)

    def get_all_issues(self, jql: str, fields: Optional[list[str]] = None) -> list[dict]:
        all_issues: list[dict] = []
        next_page_token: Optional[str] = None
        fetched = 0
        while True:
            result = self.search_issues(jql, fields=fields, max_results=100, next_page_token=next_page_token)
            page = result.get("issues", [])
            all_issues.extend(page)
            fetched += len(page)
            next_page_token = result.get("nextPageToken")
            logger.info("Fetched %d issues so far (nextPageToken: %s).", fetched, bool(next_page_token))
            if not page or not next_page_token:
                break
        return all_issues

    def get_project_issues(self, project_key: str) -> list[dict]:
        jql = f"project = {project_key} ORDER BY created DESC"
        fields = ["summary", "description", "status", "assignee", "priority", "issuetype", "labels", "created", "updated"]
        return self.get_all_issues(jql, fields=fields)

    def normalise_issue(self, issue: dict) -> dict:
        """Flatten raw Jira issue into a clean dict."""
        fields = issue.get("fields", {})
        desc = extract_text_from_adf(fields.get("description"))
        return {
            "key": issue.get("key", ""),
            "summary": fields.get("summary", "(No title)"),
            "description": desc,
            "status": (fields.get("status") or {}).get("name", "Unknown"),
            "issue_type": (fields.get("issuetype") or {}).get("name", "Unknown"),
            "priority": (fields.get("priority") or {}).get("name", "Medium"),
            "assignee": ((fields.get("assignee") or {}).get("displayName") or "Unassigned"),
            "labels": fields.get("labels") or [],
            "created": fields.get("created", ""),
            "updated": fields.get("updated", ""),
            "url": f"{self.base_url}/browse/{issue.get('key', '')}",
        }
