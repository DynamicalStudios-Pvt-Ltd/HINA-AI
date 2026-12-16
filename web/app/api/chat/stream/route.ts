import { NextRequest } from "next/server";

export async function POST(req: NextRequest) {
  const apiOrigin = (process.env.HINA_API_ORIGIN || "http://127.0.0.1:8787").replace(/\/$/, "");
  try {
    const body = await req.text();
    const res = await fetch(`${apiOrigin}/api/chat/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        cookie: req.headers.get("cookie") || "",
      },
      body,
      signal: AbortSignal.timeout(120_000),
    });
    return new Response(res.body, {
      status: res.status,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    });
  } catch (err) {
    return new Response(`data: ${JSON.stringify({ type: "error", error: String(err) })}\n\n`, {
      status: 502,
      headers: { "Content-Type": "text/event-stream; charset=utf-8" },
    });
  }
}
