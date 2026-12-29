// Vesper Ledger — comments backend as a Pages _worker.js (advanced mode).
// THIS is the form deploy_v3.py can ship: copy to site/_worker.js and copy
// ops/comments-routes.json to site/_routes.json BEFORE running deploy_v3.py
// (build.py wipes site/, so the copy must happen after build, or build.py
// must learn to emit both files). Binding required: COMMENTS_DB (D1).
// Generated from functions/api/comments.js — keep the two in sync; edit the
// Function first, then regenerate this file (see ops/comments-backend.md).
// Everything except /api/comments falls through to the static site.

const SLUG_RE = /^[a-z0-9][a-z0-9-]{0,80}$/;
const MAX_NAME = 40;
const MAX_BODY = 1000;
const MIN_BODY = 2;
const RATE_PER_MINUTE = 3;   // per IP hash
const RATE_PER_HOUR = 10;    // per IP hash

// Held for moderation (status=pending), never auto-published.
const LINK_RE = /(https?:\/\/|www\.|\b[a-z0-9-]+\.(com|net|org|io|xyz|top|info|biz|me|co|ru|cn|click|link|site|online)\b|t\.me\/|wa\.me\/)/i;
const SPAM_RE = /\b(casino|viagra|cialis|porn|xxx|free money|crypto giveaway|bitcoin doubler|make money fast|work from home \$\d|seo service|backlinks?|buy followers|loan offer)\b/i;
const PROFANITY_RE = /\b(fuck|shit|bitch|bastard|asshole|dickhead|motherfucker|nigger|faggot)\b|كس|شرموط|قحبة|زبي|طيز/i;

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
      'x-content-type-options': 'nosniff',
    },
  });
}

// Escape on output so a comment can never become markup, even if a future
// client renders with innerHTML. (Current client also uses textContent.)
function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function clean(s, max) {
  return String(s ?? '')
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
    .replace(/\r\n?/g, '\n')
    .trim()
    .slice(0, max);
}

async function ipHash(request) {
  const ip = request.headers.get('cf-connecting-ip') || 'unknown';
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode('vesper-comments:' + ip));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function needsModeration(name, body) {
  const text = name + ' ' + body;
  if (LINK_RE.test(text) || SPAM_RE.test(text) || PROFANITY_RE.test(text)) return true;
  if (/(.)\1{9,}/.test(body)) return true;              // aaaaaaaaaa…
  if ((body.match(/!/g) || []).length > 8) return true; // shout spam
  const letters = body.replace(/[^A-Za-z]/g, '');
  if (letters.length > 30 && letters === letters.toUpperCase()) return true;
  return false;
}

export async function handleComments(request, env) {
  if (!env || !env.COMMENTS_DB) return json({ error: 'Comments are not available yet.' }, 503);
  const url = new URL(request.url);

  if (request.method === 'GET') {
    const slug = url.searchParams.get('slug') || '';
    if (!SLUG_RE.test(slug)) return json({ error: 'Missing or invalid story.' }, 400);
    const { results } = await env.COMMENTS_DB.prepare(
      `SELECT id, name, body, created_at FROM comments
        WHERE slug = ? AND status = 'approved'
        ORDER BY created_at DESC, id DESC LIMIT 50`
    ).bind(slug).all();
    const comments = (results || []).reverse().map((c) => ({
      id: c.id, name: esc(c.name), body: esc(c.body), created_at: c.created_at,
    }));
    return json({ comments });
  }

  if (request.method === 'POST') {
    const raw = await request.text();
    if (raw.length > 8192) return json({ error: 'Comment is too long.' }, 413);
    let data;
    try { data = JSON.parse(raw); } catch { return json({ error: 'Invalid request.' }, 400); }

    // Honeypot: real visitors never fill the hidden "website" field.
    // Pretend success, store nothing.
    if (data.website) return json({ ok: true, status: 'approved', comment: null }, 201);

    const slug = clean(data.slug, 81);
    const name = clean(data.name, MAX_NAME).replace(/\s+/g, ' ');
    const body = clean(data.body, MAX_BODY);
    if (!SLUG_RE.test(slug)) return json({ error: 'Missing or invalid story.' }, 400);
    if (name.length < 2) return json({ error: 'Please add your name.' }, 400);
    if (body.length < MIN_BODY) return json({ error: 'Please write a little more.' }, 400);

    const hash = await ipHash(request);
    const now = Date.now();
    const recent = await env.COMMENTS_DB.prepare(
      `SELECT
         SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS per_minute,
         COUNT(*) AS per_hour
       FROM comments WHERE ip_hash = ? AND created_at >= ?`
    ).bind(new Date(now - 60_000).toISOString(), hash, new Date(now - 3_600_000).toISOString()).first();
    if (recent && (Number(recent.per_minute) >= RATE_PER_MINUTE || Number(recent.per_hour) >= RATE_PER_HOUR)) {
      return json({ error: 'Too many comments in a short time. Please wait a little.' }, 429);
    }

    const dupe = await env.COMMENTS_DB.prepare(
      `SELECT id FROM comments WHERE ip_hash = ? AND slug = ? AND body = ? AND created_at >= ? LIMIT 1`
    ).bind(hash, slug, body, new Date(now - 600_000).toISOString()).first();

    const status = (dupe || needsModeration(name, body)) ? 'pending' : 'approved';
    const created_at = new Date(now).toISOString();
    const res = await env.COMMENTS_DB.prepare(
      `INSERT INTO comments (slug, name, body, status, ip_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)`
    ).bind(slug, name, body, status, hash, created_at).run();

    return json({
      ok: true,
      status,
      comment: status === 'approved'
        ? { id: res?.meta?.last_row_id ?? null, name: esc(name), body: esc(body), created_at }
        : null,
    }, 201);
  }

  return json({ error: 'Method not allowed.' }, 405);
}


export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/api/comments') return handleComments(request, env);
    if (url.pathname.startsWith('/api/')) {
      return new Response(JSON.stringify({ error: 'Not found.' }), {
        status: 404, headers: { 'content-type': 'application/json; charset=utf-8' },
      });
    }
    return env.ASSETS.fetch(request);
  },
};
