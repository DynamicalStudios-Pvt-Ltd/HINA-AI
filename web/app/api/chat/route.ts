import { NextRequest, NextResponse } from "next/server";

export async function POST(req: NextRequest) {
  const apiOrigin = (process.env.HINA_API_ORIGIN || "http://127.0.0.1:8787").replace(/\/$/, "");
  try {
    const body = await req.text();
    const res = await fetch(`${apiOrigin}/api/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        cookie: req.headers.get("cookie") || "",
      },
      body,
      signal: AbortSignal.timeout(120_000),
    });
    const text = await res.text();
    return new NextResponse(text, {
      status: res.status,
      headers: { "Content-Type": res.headers.get("content-type") || "application/json" },
    });
  } catch (err) {
    return NextResponse.json({ error: `Backend error: ${String(err)}` }, { status: 502 });
  }
}
