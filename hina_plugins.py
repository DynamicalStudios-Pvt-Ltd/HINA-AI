"""
H.I.N.A v3.5 — Built-in Plugins, Connected Apps & Repeatable Skills Engine
===========================================================================
DynamicalStudios Pvt Ltd

Provides real, zero-dependency plugins and chat skill execution:
- Live Web Search & Webpage Reader (`web_search`, `fetch_url`)
- GitHub Repo & Issue Lookup (`github` — public or PAT token)
- Custom Webhook / Slack / Discord Sender (`webhook`)
- Notion Workspace Search (`notion`)
- Live Weather (`weather`) & Wikipedia (`wiki`)
- Document Studio Skill (`docs` — .pdf, .docx, .pptx, .xlsx generation)
- Custom Personal Skills (`skills` triggers & prompt templates)
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Tuple


PLUGIN_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "web_search",
        "name": "Live Web Search & Reader",
        "cat": "Apps",
        "desc": "DuckDuckGo & webpage reader",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "",
        "sample_cmd": "/fetch https://example.com",
    },
    {
        "id": "github",
        "name": "GitHub",
        "cat": "Developer",
        "desc": "Repos, issues & commits",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "Optional GitHub PAT (ghp_...) for private repos",
        "sample_cmd": "/github DynamicalStudios-Pvt-Ltd/HINA-AI",
    },
    {
        "id": "wiki",
        "name": "Wikipedia Knowledge",
        "cat": "Research",
        "desc": "Encyclopedia summaries",
        "requires_secret": False,
        "builtin_active": True,
        "sample_cmd": "/wiki Transformer deep learning",
        "placeholder": "",
    },
    {
        "id": "weather",
        "name": "Live Weather",
        "cat": "Apps",
        "desc": "Live city forecasts",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "Default city (optional, e.g. Mumbai)",
        "sample_cmd": "/weather London",
    },
    {
        "id": "webhook",
        "name": "Custom Webhook",
        "cat": "Developer",
        "desc": "Discord, Slack & REST webhooks",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "https://hooks.example.com/... webhook URL",
        "sample_cmd": "/webhook Build finished cleanly!",
    },
    {
        "id": "notion",
        "name": "Notion",
        "cat": "Productivity",
        "desc": "Workspace page search",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Notion secret (secret_... or ntn_...)",
        "sample_cmd": "/plugin notion roadmap",
    },
    {
        "id": "gmail",
        "name": "Gmail",
        "cat": "Google",
        "desc": "Google OAuth & SMTP mail",
        "requires_secret": False,
        "builtin_active": False,
        "placeholder": "",
    },
    {
        "id": "developer_api",
        "name": "Developer API",
        "cat": "Developer",
        "section": "everyday",
        "desc": "OpenAI-compatible REST & SDK",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "",
    },
    {
        "id": "google_workspace",
        "name": "Google Workspace",
        "cat": "Google",
        "section": "recommended",
        "desc": "Docs, Drive, Sheets & Calendar",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "OAuth Client / MCP Workspace bridge URL or token",
    },
    {
        "id": "youtube",
        "name": "YouTube",
        "cat": "Google",
        "section": "everyday",
        "desc": "Search videos, transcripts & playlists",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "YouTube Data API v3 Key (optional for public MCP)",
    },
    {
        "id": "youtube_music",
        "name": "YouTube Music",
        "cat": "Google",
        "section": "recommended",
        "desc": "Play, search & discover music playlists",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "YouTube Music OAuth / session token",
    },
    {
        "id": "google_photos",
        "name": "Google Photos",
        "cat": "Google",
        "section": "everyday",
        "desc": "Search albums, memories & photo library",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Google Photos OAuth Client / MCP bridge token",
    },
    {
        "id": "canva",
        "name": "Canva",
        "cat": "Productivity",
        "section": "recommended",
        "desc": "Create, edit, resize & export Canva designs",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Canva Connect OAuth / MCP Server Token",
    },
    {
        "id": "dropbox",
        "name": "Dropbox",
        "cat": "Productivity",
        "section": "recommended",
        "desc": "Search, upload & summarize Dropbox files",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Dropbox App Access Token (sl....)",
    },
    {
        "id": "shopify",
        "name": "Shopify",
        "cat": "Business",
        "section": "recommended",
        "desc": "Set up store, manage orders & products",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Shopify Admin API Token + Store Domain",
    },
    {
        "id": "monday",
        "name": "monday.com",
        "cat": "Business",
        "section": "business",
        "desc": "Manage monday boards, sprints & items",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "monday.com API v2 Token",
    },
    {
        "id": "adobe",
        "name": "Adobe",
        "cat": "Productivity",
        "section": "everyday",
        "desc": "PDF Services, Express & creative assets",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Adobe Developer Client Token",
    },
    {
        "id": "bigin",
        "name": "Bigin CRM",
        "cat": "Business",
        "section": "business",
        "desc": "AI-powered CRM pipelines, contacts & deals",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Zoho Bigin OAuth / CRM API Token",
    },
    {
        "id": "wix",
        "name": "Wix",
        "cat": "Business",
        "section": "business",
        "desc": "Build, manage & automate Wix sites",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Wix Headless / API Key",
    },
    {
        "id": "anydo",
        "name": "Any.do",
        "cat": "Productivity",
        "section": "everyday",
        "desc": "Sync to-dos, reminders & daily planner",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Any.do API Token",
    },
    {
        "id": "granola",
        "name": "Granola",
        "cat": "Business",
        "section": "business",
        "desc": "Search & summarize meeting notes",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Granola MCP / API Token",
    },
    {
        "id": "telegram",
        "name": "Telegram Bot",
        "cat": "Apps",
        "section": "recommended",
        "desc": "Two-way Telegram Bot gateway & alerts",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "BotFather Token (123456:ABC...)",
    },
]

_EXTRA_PLATFORM_SPECS = [
    # Google & Productivity
    ("gdrive", "Google Drive", "Google", "Search & list files in Drive", "Google OAuth token", "https://www.googleapis.com/drive/v3", "/files", "Authorization", "Bearer "),
    ("gdocs", "Google Docs", "Google", "Read & create structured Docs", "Google OAuth token", "https://docs.googleapis.com/v1", "/documents", "Authorization", "Bearer "),
    ("gsheets", "Google Sheets", "Google", "Read & append spreadsheet rows", "Google OAuth token", "https://sheets.googleapis.com/v4", "/spreadsheets", "Authorization", "Bearer "),
    ("gcalendar", "Google Calendar", "Google", "List schedule & create events", "Google OAuth token", "https://www.googleapis.com/calendar/v3", "/calendars/primary/events", "Authorization", "Bearer "),
    ("airtable", "Airtable Base", "Productivity", "Query & insert Airtable rows", "Airtable PAT (pat...)", "https://api.airtable.com/v0", "/meta/bases", "Authorization", "Bearer "),
    ("todoist", "Todoist Tasks", "Productivity", "Create & prioritize tasks", "Todoist API Token", "https://api.todoist.com/rest/v2", "/tasks", "Authorization", "Bearer "),
    # Communication & Voice
    ("slack", "Slack Workspace", "Communication", "Post messages & list channels", "Slack Bot Token (xoxb-...)", "https://slack.com/api", "/conversations.list", "Authorization", "Bearer "),
    ("discord", "Discord Bot", "Communication", "Manage Discord server channels", "Discord Bot Token", "https://discord.com/api/v10", "/users/@me", "Authorization", "Bot "),
    ("msteams", "Microsoft Teams", "Communication", "Teams messages via Microsoft Graph", "Microsoft OAuth Token", "https://graph.microsoft.com/v1.0", "/me/joinedTeams", "Authorization", "Bearer "),
    ("whatsapp", "WhatsApp Cloud", "Communication", "Send WhatsApp Cloud messages", "Meta WhatsApp Token", "https://graph.facebook.com/v20.0", "/me", "Authorization", "Bearer "),
    ("twilio_voice", "Twilio Voice & SMS", "Communication", "Place/answer calls & send SMS", 'JSON {"account_sid","auth_token","from_number"}', "https://api.twilio.com/2010-04-01", "/Accounts.json", "Authorization", "Basic "),
    ("sendgrid", "SendGrid Email", "Communication", "Transactional email delivery", "SendGrid API Key (SG....)", "https://api.sendgrid.com/v3", "/user/profile", "Authorization", "Bearer "),
    ("resend", "Resend Email", "Communication", "Developer email API", "Resend API Key (re_...)", "https://api.resend.com", "/domains", "Authorization", "Bearer "),
    # Developer Tools & Cloud
    ("jira", "Atlassian Jira", "Developer", "Search sprints & triage bugs", "Atlassian OAuth Token", "https://api.atlassian.com", "/oauth/token/accessible-resources", "Authorization", "Bearer "),
    ("linear", "Linear Issues", "Developer", "Create & triage Linear issues", "Linear API Key (lin_api_...)", "https://api.linear.app", "/graphql", "Authorization", ""),
    ("asana", "Asana Projects", "Developer", "Track Asana tasks & sprints", "Asana PAT", "https://app.asana.com/api/1.0", "/users/me", "Authorization", "Bearer "),
    ("trello", "Trello Boards", "Developer", "Manage Trello boards & cards", "Trello API Token", "https://api.trello.com/1", "/members/me/boards", "Authorization", "Bearer "),
    ("clickup", "ClickUp Spaces", "Developer", "Automate ClickUp lists & tasks", "ClickUp Token (pk_...)", "https://api.clickup.com/api/v2", "/team", "Authorization", ""),
    ("gitlab", "GitLab DevOps", "Developer", "Pipelines, merge requests & repos", "GitLab PAT", "https://gitlab.com/api/v4", "/projects", "PRIVATE-TOKEN", ""),
    ("bitbucket", "Bitbucket Cloud", "Developer", "Query repos & pull requests", "Bitbucket Token", "https://api.bitbucket.org/2.0", "/user", "Authorization", "Bearer "),
    ("vercel", "Vercel Deployments", "Developer", "Inspect builds & live domains", "Vercel Token", "https://api.vercel.com", "/v9/projects", "Authorization", "Bearer "),
    ("cloudflare", "Cloudflare Workers", "Developer", "DNS zones, Workers & KV", "Cloudflare API Token", "https://api.cloudflare.com/client/v4", "/zones", "Authorization", "Bearer "),
    ("netlify", "Netlify Sites", "Developer", "Monitor deploys & builds", "Netlify PAT", "https://api.netlify.com/api/v1", "/sites", "Authorization", "Bearer "),
    ("sentry", "Sentry Errors", "Developer", "Fetch unresolved stacktraces", "Sentry Auth Token", "https://sentry.io/api/0", "/projects/", "Authorization", "Bearer "),
    ("render", "Render Cloud", "Developer", "Manage Render web services", "Render API Key (rnd_...)", "https://api.render.com/v1", "/services", "Authorization", "Bearer "),
    ("railway", "Railway Deploy", "Developer", "Inspect Railway deployments", "Railway API Token", "https://backboard.railway.app/graphql/v2", "", "Authorization", "Bearer "),
    ("dockerhub", "Docker Hub", "Developer", "Inspect container repositories", "Docker Hub PAT", "https://hub.docker.com/v2", "/user/", "Authorization", "Bearer "),
    # E-Commerce & Billing
    ("stripe", "Stripe Billing", "Business", "Customers, invoices & balance", "Stripe Secret Key (sk_...)", "https://api.stripe.com/v1", "/balance", "Authorization", "Bearer "),
    ("razorpay", "Razorpay Payments", "Business", "Payment links, orders & settlements", "Base64 key_id:key_secret", "https://api.razorpay.com/v1", "/orders", "Authorization", "Basic "),
    ("lemonsqueezy", "Lemon Squeezy", "Business", "SaaS checkout & license keys", "Lemon Squeezy API Key", "https://api.lemonsqueezy.com/v1", "/users/me", "Authorization", "Bearer "),
    ("woocommerce", "WooCommerce", "Business", "WordPress catalog & stock", "WooCommerce Key", "https://example.com/wp-json/wc/v3", "/products", "Authorization", "Basic "),
    ("paypal", "PayPal Commerce", "Business", "Transactions & merchant balances", "PayPal OAuth Token", "https://api-m.paypal.com/v1", "/reporting/balances", "Authorization", "Bearer "),
    ("gumroad", "Gumroad Store", "Business", "Digital sales & license checks", "Gumroad Access Token", "https://api.gumroad.com/v2", "/products", "Authorization", "Bearer "),
    ("square", "Square POS", "Business", "Catalog items & locations", "Square Access Token", "https://connect.squareup.com/v2", "/locations", "Authorization", "Bearer "),
    ("etsy", "Etsy Marketplace", "Business", "Shop listings & receipts", "Etsy OpenAPI Key", "https://openapi.etsy.com/v3", "/application/openapi-ping", "x-api-key", ""),
    # CRM, Support & Design/Social/Data
    ("hubspot", "HubSpot CRM", "Business", "Contacts, deals & tickets", "HubSpot Private App Token", "https://api.hubapi.com", "/crm/v3/objects/contacts", "Authorization", "Bearer "),
    ("salesforce", "Salesforce CRM", "Business", "Accounts, leads & SOQL queries", "Salesforce OAuth Token", "https://login.salesforce.com/services/data/v60.0", "/sobjects", "Authorization", "Bearer "),
    ("pipedrive", "Pipedrive Deals", "Business", "Sales pipelines & activities", "Pipedrive API Token", "https://api.pipedrive.com/v1", "/deals", "x-api-token", ""),
    ("zendesk", "Zendesk Support", "Business", "Fetch support tickets & replies", "Zendesk API Token", "https://api.zendesk.com/api/v2", "/tickets.json", "Authorization", "Bearer "),
    ("intercom", "Intercom Inbox", "Business", "Customer chats & lead tags", "Intercom Access Token", "https://api.intercom.io", "/conversations", "Authorization", "Bearer "),
    ("calendly", "Calendly Booking", "Productivity", "Scheduled meetings & invitees", "Calendly PAT", "https://api.calendly.com", "/users/me", "Authorization", "Bearer "),
    ("spotify", "Spotify Playback", "Apps", "Playlists, playback & tracks", "Spotify OAuth Token", "https://api.spotify.com/v1", "/me/player", "Authorization", "Bearer "),
    ("twitter_x", "X / Twitter API", "Apps", "Publish posts & read mentions", "X OAuth 2.0 Bearer", "https://api.x.com/2", "/users/me", "Authorization", "Bearer "),
    ("reddit", "Reddit Data", "Research", "Monitor subreddits & threads", "Reddit OAuth Token", "https://oauth.reddit.com", "/api/v1/me", "Authorization", "Bearer "),
    ("linkedin", "LinkedIn Profile", "Business", "Profile & company updates", "LinkedIn OAuth Token", "https://api.linkedin.com/v2", "/userinfo", "Authorization", "Bearer "),
    ("figma", "Figma Design", "Productivity", "Design tokens & components", "Figma PAT", "https://api.figma.com/v1", "/me", "X-Figma-Token", ""),
    ("wordpress", "WordPress REST", "Productivity", "Draft & publish blog posts", "WordPress App Token", "https://public-api.wordpress.com/wp/v2", "/posts", "Authorization", "Bearer "),
    ("supabase", "Supabase Postgres", "Developer", "Manage Postgres projects & APIs", "Supabase Token", "https://api.supabase.com/v1", "/projects", "Authorization", "Bearer "),
    ("zapier", "Zapier Webhooks", "Developer", "Trigger 7,000+ cloud Zaps", "Zapier Catch URL / Key", "https://hooks.zapier.com", "/hooks/catch", "X-Webhook-Key", ""),
    ("n8n", "n8n Self-Hosted", "Developer", "Trigger & monitor n8n flows", "n8n API Key", "http://127.0.0.1:5678/api/v1", "/workflows", "X-N8N-API-KEY", ""),
]

_UNIVERSAL_REST_MAP: Dict[str, Tuple[str, str, str, str]] = {}
for _aid, _aname, _acat, _adesc, _aph, _abase, _aep, _ahdr, _apfx in _EXTRA_PLATFORM_SPECS:
    PLUGIN_CATALOG.append({
        "id": _aid,
        "name": _aname,
        "cat": _acat,
        "section": "recommended" if _acat in ("Google", "Business") else "everyday",
        "desc": _adesc,
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": _aph,
        "sample_cmd": f"/plugin {_aid} status",
    })
    _UNIVERSAL_REST_MAP[_aid] = (_abase, _aep, _ahdr, _apfx)



class _VisibleTextExtractor(HTMLParser):
    """Strip scripts/styles and collect readable text from HTML."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            txt = " ".join(data.split())
            if txt:
                self.parts.append(txt)


def _is_safe_public_url(url: str) -> Tuple[bool, str]:
    """Validate HTTP(S) URL and block loopback / private network SSRF targets."""
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "Only public http:// or https:// URLs are allowed."
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return False, "Localhost/loopback URLs are blocked for security."
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(host))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or internal network addresses are blocked."
    except Exception:
        pass
    return True, parsed.geturl()


def fetch_webpage_text(url: str, max_chars: int = 12000) -> str:
    """Fetch a public webpage or raw source file and extract readable text."""
    ok, clean_or_err = _is_safe_public_url(url)
    if not ok:
        raise ValueError(clean_or_err)
    req = urllib.request.Request(
        clean_or_err,
        headers={"User-Agent": "DynamicalStudios-HINA/3.5 (+https://github.com/DynamicalStudios-Pvt-Ltd/HINA-AI)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        raw = resp.read(250_000).decode("utf-8", errors="replace")
    if "html" in ctype or "<html" in raw[:400].lower():
        parser = _VisibleTextExtractor()
        parser.feed(raw)
        txt = " ".join(parser.parts)
    else:
        txt = "\n".join(line.rstrip() for line in raw.splitlines()).strip()
    return txt[:max_chars] + ("..." if len(txt) > max_chars else "")


def run_plugin_action(
    plugin_id: str,
    query: str = "",
    action: str = "query",
    secret: str = "",
    web_lookup_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[bool, str]:
    """Execute a real built-in or user-connected plugin action cleanly."""
    pid = (plugin_id or "").strip().lower()
    q = (query or "").strip()

    if pid in ("web_search", "fetch_url", "fetch"):
        if q.startswith(("http://", "https://")):
            try:
                summary = fetch_webpage_text(q)
                return True, f"Fetched `{q}`:\n\n{summary}"
            except Exception as exc:
                return False, f"Could not fetch URL: {exc}"
        if not q:
            return False, "Provide a search query or https:// URL."
        if web_lookup_fn:
            res = web_lookup_fn(q)
            if res:
                return True, res
        return True, run_plugin_action("wiki", query=q)[1]

    if pid == "wiki":
        if not q:
            return False, "Provide a topic for Wikipedia lookup."
        slug = urllib.parse.quote(q.replace(" ", "_"))
        try:
            req = urllib.request.Request(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
                headers={"User-Agent": "DynamicalStudios-HINA/3.5"},
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                d = json.loads(r.read().decode("utf-8"))
            title = d.get("title", q)
            ext = d.get("extract", "").strip()
            if ext:
                return True, f"**{title} (Wikipedia):**\n{ext}"
            return False, f"No Wikipedia summary found for '{q}'."
        except Exception as exc:
            return False, f"Wikipedia lookup failed: {exc}"

    if pid == "weather":
        city = q or secret or "London"
        try:
            url = f"https://wttr.in/{urllib.parse.quote(city)}?format=3"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                line = r.read().decode("utf-8", errors="replace").strip()
            return True, f"Weather update: {line}"
        except Exception as exc:
            return False, f"Weather lookup failed: {exc}"

    if pid == "github":
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "DynamicalStudios-HINA/3.5"}
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        try:
            if action == "test":
                ep = "https://api.github.com/user" if secret else "https://api.github.com/orgs/DynamicalStudios-Pvt-Ltd"
                with urllib.request.urlopen(urllib.request.Request(ep, headers=headers), timeout=8) as r:
                    info = json.loads(r.read().decode("utf-8"))
                return True, f"GitHub connected ({info.get('login', 'ok')})."

            target = q or "DynamicalStudios-Pvt-Ltd/HINA-AI"
            if "/" in target and " " not in target:
                repo_slug = target.strip("/")
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://api.github.com/repos/{repo_slug}", headers=headers), timeout=8
                ) as r:
                    repo = json.loads(r.read().decode("utf-8"))
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://api.github.com/repos/{repo_slug}/issues?state=open&per_page=5", headers=headers),
                    timeout=8,
                ) as ir:
                    issues = json.loads(ir.read().decode("utf-8"))
                iss_txt = "\n".join(f"- #{i['number']}: {i['title']}" for i in issues[:5]) or "None open"
                return True, (
                    f"**GitHub `{repo.get('full_name', repo_slug)}`** ⭐ {repo.get('stargazers_count', 0)} · "
                    f"Forks {repo.get('forks_count', 0)} · Branch `{repo.get('default_branch', 'main')}`\n"
                    f"{repo.get('description') or ''}\n\nOpen issues:\n{iss_txt}"
                )
            srch_url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(target)}&per_page=4"
            with urllib.request.urlopen(urllib.request.Request(srch_url, headers=headers), timeout=8) as r:
                items = (json.loads(r.read().decode("utf-8")).get("items") or [])[:4]
            lines = [f"- **{it['full_name']}** (⭐ {it['stargazers_count']}): {it.get('description') or ''}" for it in items]
            return True, "GitHub repositories:\n" + ("\n".join(lines) or "No matching repositories found.")
        except Exception as exc:
            return False, f"GitHub plugin error: {exc}"

    if pid == "notion":
        if not secret:
            return False, "Connect your Notion Integration Token in Settings -> Connect Apps first."
        hdrs = {
            "Authorization": f"Bearer {secret}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        }
        try:
            if action == "test":
                with urllib.request.urlopen(urllib.request.Request("https://api.notion.com/v1/users/me", headers=hdrs), timeout=8) as r:
                    me = json.loads(r.read().decode("utf-8"))
                return True, f"Notion connected as {me.get('name', 'Bot')}."
            body = json.dumps({"query": q, "page_size": 5}).encode("utf-8")
            with urllib.request.urlopen(urllib.request.Request("https://api.notion.com/v1/search", data=body, headers=hdrs, method="POST"), timeout=8) as r:
                res = json.loads(r.read().decode("utf-8")).get("results") or []
            titles = []
            for item in res[:5]:
                url_i = item.get("url", "")
                titles.append(f"- {item.get('object', 'page')} `{item.get('id', '')}` {url_i}")
            return True, "Notion search results:\n" + ("\n".join(titles) or "No matching Notion pages found.")
        except Exception as exc:
            return False, f"Notion plugin error: {exc}"

    if pid == "webhook":
        hook_url = secret.strip()
        if not hook_url:
            return False, "Connect a Custom Webhook URL in Settings -> Connect Apps first."
        ok, clean_or_err = _is_safe_public_url(hook_url)
        if not ok:
            return False, clean_or_err
        msg_txt = q or ("Test ping from H.I.N.A AI Studio!" if action == "test" else "H.I.N.A notification")
        payload = json.dumps({
            "source": "H.I.N.A AI Studio",
            "content": msg_txt,
            "text": msg_txt,
            "event": action,
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                clean_or_err,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "DynamicalStudios-HINA/3.5"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                return True, f"Webhook delivered (HTTP {r.status}): {msg_txt}"
        except Exception as exc:
            return False, f"Webhook delivery failed: {exc}"

    if pid == "gmail":
        tok = (secret or "").strip()
        if tok.startswith("{"):
            try:
                tok = str(json.loads(tok).get("access_token") or "").strip()
            except Exception:
                tok = ""
        if not tok:
            return False, "Connect Gmail using Google OAuth PKCE Login or paste an OAuth access token in Connect Apps."
        try:
            url = "https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults=8"
            if q and action != "test":
                url += "&q=" + urllib.parse.quote(q)
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
            with urllib.request.urlopen(req, timeout=10) as r:
                msgs = json.loads(r.read().decode("utf-8")).get("messages") or []
            return True, f"Gmail connected ({len(msgs)} messages fetched): " + ", ".join(m.get("id", "") for m in msgs[:5])
        except Exception as exc:
            return False, f"Gmail plugin error: {exc}"

    if pid == "shopify":
        raw_s = (secret or "").strip()
        shop, tok = "", raw_s
        if raw_s.startswith("{"):
            try:
                parsed_s = json.loads(raw_s)
                shop = str(parsed_s.get("shop") or "").replace("https://", "").replace("http://", "").strip("/")
                tok = str(parsed_s.get("token") or parsed_s.get("access_token") or "").strip()
            except Exception:
                pass
        elif "|" in raw_s:
            shop, tok = [x.strip() for x in raw_s.split("|", 1)]
        if not shop or not tok:
            return False, 'Connect Shopify using JSON `{"shop":"store.myshopify.com","token":"shpat_..."}` in Connect Apps.'
        try:
            base = f"https://{shop}/admin/api/2024-10"
            if q.lower().startswith("create "):
                title = q[7:].strip() or "New Studio Item"
                body = json.dumps({"product": {"title": title, "status": "draft"}}).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/products.json",
                    data=body,
                    headers={"X-Shopify-Access-Token": tok, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=12) as r:
                    p = json.loads(r.read().decode("utf-8")).get("product") or {}
                return True, f"Created Shopify draft product `{p.get('title', title)}` (ID {p.get('id', '?')})."
            req = urllib.request.Request(f"{base}/products.json?limit=5", headers={"X-Shopify-Access-Token": tok})
            with urllib.request.urlopen(req, timeout=10) as r:
                prods = json.loads(r.read().decode("utf-8")).get("products") or []
            return True, "Shopify products:\n" + ("\n".join(f"- {p.get('title')} ({p.get('status')})" for p in prods) or "No products found.")
        except Exception as exc:
            return False, f"Shopify plugin error: {exc}"

    if pid in _UNIVERSAL_REST_MAP:
        base_u, def_ep, hdr_name, hdr_pfx = _UNIVERSAL_REST_MAP[pid]
        tok = (secret or "").strip()
        if not tok:
            return False, f"Connect {pid} credentials in Settings -> Connect Apps first."
        target_ep = q if q.startswith("/") else def_ep
        full_url = f"{base_u.rstrip('/')}{target_ep}"
        ok_u, clean_u_or_err = _is_safe_public_url(full_url)
        if not ok_u and not full_url.startswith("http://127.0.0.1"):
            return False, clean_u_or_err
        try:
            req = urllib.request.Request(
                full_url,
                headers={hdr_name: f"{hdr_pfx}{tok}", "Accept": "application/json", "User-Agent": "HINA-Studio/3.7"},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                body_txt = r.read(4000).decode("utf-8", errors="replace")
            return True, f"{pid} OK (HTTP {r.status}): {body_txt[:800]}"
        except Exception as exc:
            return False, f"{pid} plugin error: {exc}"

    return False, f"Unknown plugin '{plugin_id}'."


def mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "••••"
    return f"{s[:4]}••••{s[-4:]}"


def execute_chat_slash_skill_or_plugin(
    prompt: str,
    user_record: Optional[Dict[str, Any]] = None,
    plugin_secrets: Optional[Dict[str, str]] = None,
    web_lookup_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Handle explicit plugin/skill/document slash commands directly in chat."""
    raw = (prompt or "").strip()
    low = raw.lower()
    secrets_map = plugin_secrets or {}

    # 1. Document Skill command: /doc <fmt> <title> | <content>
    m_doc = re.match(r"^/doc\s+(pdf|docx|pptx|xlsx)\s+(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_doc:
        fmt = m_doc.group(1).lower()
        rest = m_doc.group(2).strip()
        if "|" in rest:
            title, body = [x.strip() for x in rest.split("|", 1)]
        else:
            title, body = rest[:60], rest
        try:
            from hina_docs import create_document
            info = create_document(fmt=fmt, title=title or "H.I.N.A Document", content=body or title)
            return {
                "backend": f"skill:doc_{fmt}",
                "reply": f"Created **{info['filename']}** ({info['bytes']} bytes). Click below to download it.",
                "docs": [info],
                "tool_trace": [f"create_document({fmt}) -> {info['url']}"],
                "evolved": [],
                "learned": [],
            }
        except Exception as exc:
            return {
                "backend": "skill:doc_error",
                "reply": f"Could not create .{fmt} document: {exc}",
                "evolved": [],
                "learned": [],
            }

    # 2. Direct plugin slash commands: /github, /weather, /wiki, /fetch, /webhook, /notion, /plugin <id> <arg>
    direct_cmds = ("/github", "/weather", "/wiki", "/fetch", "/webhook", "/notion")
    for dc in direct_cmds:
        if low == dc or low.startswith(dc + " "):
            pid = dc[1:]
            arg = raw[len(dc):].strip()
            ok, out = run_plugin_action(pid, query=arg, secret=secrets_map.get(pid, ""), web_lookup_fn=web_lookup_fn)
            return {
                "backend": f"plugin:{pid}",
                "reply": out if ok else f"⚠️ {out}",
                "tool_trace": [f"plugin:{pid}({arg[:50]})"],
                "evolved": [],
                "learned": [],
            }

    m_plug = re.match(r"^/plugin\s+([a-zA-Z0-9_\-]+)(?:\s+(.*))?$", raw, flags=re.DOTALL)
    if m_plug:
        pid = m_plug.group(1).lower()
        arg = (m_plug.group(2) or "").strip()
        ok, out = run_plugin_action(pid, query=arg, secret=secrets_map.get(pid, ""), web_lookup_fn=web_lookup_fn)
        return {
            "backend": f"plugin:{pid}",
            "reply": out if ok else f"⚠️ {out}",
            "tool_trace": [f"plugin:{pid}({arg[:50]})"],
            "evolved": [],
            "learned": [],
        }

    return None


def resolve_personal_skill_prompt(prompt: str, user_record: Optional[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Expand `/skill <name> ...` or include user's active skills context cleanly."""
    raw = (prompt or "").strip()
    skills = ((user_record or {}).get("settings") or {}).get("skills") or []
    active_notes: List[str] = []

    m_sk = re.match(r"^/skill\s+([^\s:]+)(?:\s+(.*))?$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_sk:
        target = m_sk.group(1).strip().lower()
        tail = (m_sk.group(2) or "").strip()
        for sk in skills:
            sk_name = str(sk.get("name", "")).strip()
            sk_trig = str(sk.get("trigger", "")).strip().lower().lstrip("/")
            if target in (sk_name.lower(), sk_trig, str(sk.get("id", "")).lower()):
                tpl = str(sk.get("prompt") or sk.get("description") or "").strip()
                expanded = f"[Follow Skill '{sk_name}': {tpl}]\nUser input: {tail or sk_name}"
                return expanded, [f"skill:{sk_name}"]

    for sk in skills:
        if sk.get("builtin"):
            continue
        sk_name = str(sk.get("name", "")).strip()
        sk_prompt = str(sk.get("prompt") or sk.get("description") or "").strip()
        sk_trig = str(sk.get("trigger", "")).strip().lower()
        if sk_trig and sk_trig in raw.lower():
            active_notes.append(f"[Matched Skill '{sk_name}': {sk_prompt}]")
        elif sk_name and sk_prompt:
            active_notes.append(f"[Available Skill '{sk_name}': {sk_prompt[:120]}]")
    return raw, active_notes
