import os
import sys
import urllib.parse
import re
from pathlib import Path
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from playwright.async_api import async_playwright

project_dir = Path(__file__).resolve().parent
load_dotenv(dotenv_path=project_dir / ".env")
load_dotenv(dotenv_path=project_dir / "penv", override=False)

mcp = FastMCP("EnterpriseLinkedIn", log_level="DEBUG" if os.getenv("FASTMCP_LOG_LEVEL") == "DEBUG" else "WARNING")

LINKEDIN_BASE_URL = "https://www.linkedin.com"

profile_path = Path(os.getenv("LINKEDIN_PROFILE_DIR", str(project_dir / ".linkedin_chrome_profile"))).expanduser()
PROFILE_DIR = (profile_path if profile_path.is_absolute() else project_dir / profile_path).resolve()

async def _create_linkedin_context(playwright, headless: bool = True):
    launch_args = ["--no-sandbox", "--disable-dev-shm-usage"]
    if headless:
        launch_args.append("--headless=new")

    context = await playwright.chromium.launch_persistent_context(
        user_data_dir=str(PROFILE_DIR),
        headless=headless,
        locale="en-US",
        args=launch_args,
    )
    return context, context


@mcp.tool()
async def get_my_linkedin_profile() -> dict:
    """Verify LinkedIn authentication via /feed/ and read your profile headline & summary."""
    async with async_playwright() as p:
        browser, context = await _create_linkedin_context(p, headless=True)
        try:
            page = await context.new_page()
            await page.goto(f"{LINKEDIN_BASE_URL}/feed/", wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(3000)

            if "/login" in page.url or "/authwall" in page.url:
                raise RuntimeError("LinkedIn session expired. Run 'uv run python playwright_linkedin_mcp_server.py --login'.")

            profile_link = await page.query_selector("a[href*='/in/']")
            profile_url = await profile_link.get_attribute("href") if profile_link else ""
            if profile_url and profile_url.startswith("/"):
                profile_url = f"{LINKEDIN_BASE_URL}{profile_url}"

            sidebar_text = await page.inner_text("main")
            return {
                "authenticated": True,
                "profile_url": profile_url,
                "feed_summary": " ".join(sidebar_text.split())[:1500],
            }
        finally:
            await context.close()
            if browser is not context:
                await browser.close()


@mcp.tool()
async def search_linkedin_jobs(
    keywords: str,
    location: str = "",
    easy_apply_only: bool = False,
    limit: int = 5,
) -> list[dict]:
    """Search LinkedIn jobs using authenticated session; prioritizes Easy Apply and includes top UAE matches."""
    async with async_playwright() as p:
        browser, context = await _create_linkedin_context(p, headless=True)
        try:
            page = await context.new_page()
            jobs: list[dict] = []
            seen_urls: set[str] = set()

            # Try Easy Apply first, then broaden to all UAE jobs if < limit
            search_passes = [True, False] if not easy_apply_only else [True]
            for only_ea in search_passes:
                if len(jobs) >= limit:
                    break
                params = {
                    "keywords": keywords,
                    "location": location,
                    "f_TPR": "r2592000",  # Past 30 days
                }
                if only_ea:
                    params["f_AL"] = "true"

                search_url = f"{LINKEDIN_BASE_URL}/jobs/search/?" + urllib.parse.urlencode(params)
                await page.goto(search_url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(3500)

                if "/login" in page.url or "/authwall" in page.url:
                    raise RuntimeError("LinkedIn session expired. Run 'uv run python playwright_linkedin_mcp_server.py --login'.")

                links = await page.query_selector_all("a[href*='/jobs/view/']")
                for link in links:
                    href = await link.get_attribute("href")
                    if not href:
                        continue
                    clean_url = href.split("?")[0].replace("https://linkedin.com", "https://linkedin.com")
                    if clean_url.startswith("/"):
                        clean_url = f"{LINKEDIN_BASE_URL}{clean_url}"
                    if clean_url in seen_urls:
                        continue

                    raw_title = (await link.inner_text()).strip()
                    title = " ".join(raw_title.split())
                    if not title:
                        continue

                    card_text = await link.evaluate(
                        "el => (el.closest('li, div.job-card-container, div.base-card') || el.parentElement).innerText"
                    )
                    lines = [ln.strip() for ln in card_text.splitlines() if ln.strip() and ln.strip() != title]
                    company = lines[0] if len(lines) > 0 else "Unknown"
                    loc = lines[1] if len(lines) > 1 else location

                    seen_urls.add(clean_url)
                    jobs.append({
                        "source": "linkedin",
                        "title": title,
                        "company": company,
                        "location": loc,
                        "easy_apply": only_ea or ("easy apply" in card_text.lower()),
                        "url": clean_url,
                    })
                    if len(jobs) >= limit:
                        break

            return jobs
        finally:
            await context.close()
            if browser is not context:
                await browser.close()


import json

PROFILE_ANSWERS_FILE = project_dir / "candidate_profile.json"

def _load_candidate_answers() -> dict:
    if PROFILE_ANSWERS_FILE.is_file():
        return json.loads(PROFILE_ANSWERS_FILE.read_text(encoding="utf-8"))
    return {}


def _question_key(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", label.lower())).strip()


def _answer_for(label: str, answers: dict):
    custom = answers.get("questions", {})
    if isinstance(custom, dict):
        for question, value in custom.items():
            if _question_key(question) == _question_key(label):
                return value
    text = _question_key(label)
    if "salary" in text or "compensation" in text or "pay" in text:
        key = "expected_salary"
    elif "notice" in text or "availability" in text or "start date" in text:
        key = "notice_period_days"
    elif "relocat" in text or "willing to move" in text:
        key = "willing_to_relocate"
    elif "sponsor" in text:
        key = "require_sponsorship"
    elif "authorized" in text or "authorised" in text or "work permit" in text:
        key = "authorized_to_work_uae"
    elif "python" in text:
        key = "python_years"
    elif "hands on" in text or "ai ml" in text or "artificial intelligence" in text or "machine learning" in text or "generative ai" in text or "genai" in text:
        key = "ai_ml_years"
    elif "years" in text and "experience" in text:
        key = "years_of_experience"
    elif "phone" in text or "mobile" in text:
        key = "phone"
    elif "first name" in text:
        key = "first_name"
    elif "last name" in text:
        key = "last_name"
    elif "email" in text:
        key = "email"
    elif "city" in text:
        key = "city"
    else:
        return None
    return answers.get(key)


def _option_key(value: str) -> str:
    return _question_key(value).replace(" ", "")


async def _field_details(field) -> dict:
    return await field.evaluate("""el => {
        const group = el.closest('fieldset, .fb-dash-form-element, .jobs-easy-apply-form-section__grouping, .artdeco-form-element, .form-element');
        const wrapper = group || el.parentElement;
        const labels = el.labels ? Array.from(el.labels).map(label => label.innerText.trim()) : [];
        let label = labels.join(' ');
        if (el.type === 'radio' || el.type === 'checkbox') {
            if (group) label = (group.querySelector('legend, .fb-form-element-label, .fb-dash-form-element__label, label:not([for])')?.innerText || '').trim();
            if (!label) label = (wrapper?.querySelector('legend, .fb-form-element-label')?.innerText || '').trim();
        }
        if (!label && group) label = (group.querySelector('legend, .fb-form-element-label, .fb-dash-form-element__label, label')?.innerText || '').trim();
        if (!label) label = (el.getAttribute('aria-label') || (el.getAttribute('aria-labelledby') || '').split(' ').map(id => document.getElementById(id)?.innerText || '').join(' ') || el.getAttribute('placeholder') || '').trim();
        const tag = el.tagName.toLowerCase();
        return {label: label.replace(/\\s+/g, ' ').trim(), required: el.required || el.getAttribute('aria-required') === 'true' || label.includes('*'),
            type: tag === 'select' ? 'select' : (el.type || tag), value: el.value || '', checked: !!el.checked,
            option: tag === 'select' ? '' : (el.closest('label')?.innerText || el.getAttribute('aria-label') || el.value || '').trim(),
            options: tag === 'select' ? Array.from(el.options).filter(o => o.value).map(o => ({value:o.value, label:o.label})) : []};
    }""")


async def _choose_option(field, details: dict, value) -> bool:
    target = _option_key(str(value))
    if isinstance(value, bool):
        target = "yes" if value else "no"
    if details["type"] == "radio":
        option = _option_key(details["option"])
        if option not in (target, "true" if target == "yes" else "false" if target == "no" else target):
            return False
        await field.check()
        return True
    if details["type"] == "select":
        for option in details["options"]:
            if target in (_option_key(option["label"]), _option_key(option["value"])):
                await field.select_option(option["value"])
                return True
        return False
    if details["type"] == "checkbox":
        if value is True or str(value).lower() in ("yes", "true", "1"):
            await field.check()
            return True
        if value is False or str(value).lower() in ("no", "false", "0"):
            await field.uncheck()
            return True
        return False
    if value is None or value == "":
        return False
    await field.fill(str(value))
    return True


async def _autofill_easy_apply_step(page, answers: dict) -> tuple[list[str], list[str]]:
    """Fills known fields and returns filled labels and missing required questions."""
    fields = await page.query_selector_all(
        "div.jobs-easy-apply-modal input:not([type='hidden']):not([type='file']):not([type='submit']):not([type='button']), "
        "div.jobs-easy-apply-modal textarea, div.jobs-easy-apply-modal select"
    )
    filled, missing, seen = [], [], set()
    for field in fields:
        if not await field.is_visible() or not await field.is_enabled():
            continue
        details = await _field_details(field)
        label = details["label"]
        if not label or label in seen:
            continue
        if details["type"] == "radio":
            group = await page.query_selector_all("div.jobs-easy-apply-modal input[type='radio']")
            selected = False
            for candidate in group:
                other = await _field_details(candidate)
                if other["label"] == label and other["checked"]:
                    selected = True
                    break
            if selected:
                seen.add(label)
                continue
        if details["type"] in ("radio", "checkbox"):
            if details["checked"]:
                seen.add(label)
                continue
        elif details["type"] != "select" and (await field.input_value()).strip():
            seen.add(label)
            continue
        elif details["type"] == "select" and details["value"] and _option_key(details["value"]) not in ("select", "selectanoption", "choose", "pleasechoose", "selectoption"):
            seen.add(label)
            continue
        value = _answer_for(label, answers)
        if value is None or value == "":
            if details["required"] and label not in missing:
                missing.append(label)
            continue
        if await _choose_option(field, details, value):
            filled.append(label)
            seen.add(label)
        elif details["required"] and label not in missing and details["type"] != "radio":
            missing.append(label)
    for field in fields:
        if not await field.is_visible() or not await field.is_enabled():
            continue
        details = await _field_details(field)
        if details["type"] == "radio" and details["required"] and details["label"] not in seen and details["label"] not in missing:
            missing.append(details["label"])
    return filled, missing


async def _autofill_external_portal(ext_page, answers: dict, resume_path: str = "") -> list[str]:
    """Best-effort autofill of standard contact fields and resume upload on external ATS portals."""
    filled_fields: list[str] = []

    # Upload resume if a file input is visible on the first page
    if resume_path and Path(resume_path).expanduser().is_file():
        file_input = await ext_page.query_selector("input[type='file']")
        if file_input:
            try:
                await file_input.set_input_files(str(Path(resume_path).expanduser().resolve()))
                filled_fields.append("resume")
            except Exception:
                pass

    # Auto-fill visible text/email/tel inputs matching standard labels/placeholders
    field_map = [
        (("first name", "firstname", "given name"), answers.get("first_name", ""), "first_name"),
        (("last name", "lastname", "family name", "surname"), answers.get("last_name", ""), "last_name"),
        (("email", "e-mail"), answers.get("email", ""), "email"),
        (("phone", "mobile", "telephone"), answers.get("phone", ""), "phone"),
        (("linkedin",), answers.get("linkedin_url", ""), "linkedin_url"),
        (("city", "location"), answers.get("city", ""), "city"),
    ]

    inputs = await ext_page.query_selector_all("input[type='text'], input[type='email'], input[type='tel'], input:not([type])")
    for inp in inputs:
        try:
            if not await inp.is_visible() or (await inp.input_value()).strip():
                continue
            meta = await inp.evaluate(
                """el => {
                    const label = el.closest('div, label, li')?.querySelector('label')?.innerText || '';
                    return (label + ' ' + (el.name || '') + ' ' + (el.id || '') + ' ' + (el.placeholder || '')).toLowerCase();
                }"""
            )
            for keywords, val, tag in field_map:
                if val and any(k in meta for k in keywords):
                    await inp.fill(str(val))
                    filled_fields.append(tag)
                    break
        except Exception:
            continue

    return filled_fields


async def _application_button(page, names: tuple[str, ...]):
    for name in names:
        button = await page.query_selector(f"button[aria-label='{name}'], button:has-text('{name}')")
        if button and await button.is_visible() and await button.is_enabled():
            return button
    return None


async def _application_form(page) -> bool:
    return bool(await page.query_selector("div.jobs-easy-apply-modal"))


@mcp.tool()
async def prepare_linkedin_application(
    job_url: str,
    resume_path: str = "",
    auto_submit: bool = False,
    question_answers: dict[str, str] | None = None,
) -> dict:
    """Prepares an application; auto_submit is opt-in and only submits after all required fields are known."""
    has_display = (
        os.name == "nt"
        or sys.platform == "darwin"
        or bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    )
    if not has_display:
        raise RuntimeError("LinkedIn application preparation requires a desktop browser.")

    job_url = job_url.replace("https://linkedin.com", "https://linkedin.com")
    answers = _load_candidate_answers()
    if question_answers:
        answers["questions"] = {**answers.get("questions", {}), **question_answers}
    filled_questions = []

    async with async_playwright() as p:
        browser, context = await _create_linkedin_context(p, headless=False)
        try:
            page = await context.new_page()
            await page.bring_to_front()
            await page.goto(job_url, wait_until="domcontentloaded", timeout=30000)
            await page.wait_for_timeout(2500)
            already_applied = await page.query_selector("span.artdeco-inline-feedback__message:has-text('Applied'), .jobs-s-apply--fadein:has-text('Applied')")
            if already_applied:
                return {"status": "already_applied", "url": job_url, "message": "Already applied to this role."}

            # Match LinkedIn Easy Apply whether rendered as <button> or <a>
            apply_btn = await page.query_selector(
                "button.jobs-apply-button, a.jobs-apply-button, "
                "button:has-text('Easy Apply'), a:has-text('Easy Apply'), "
                "button:has-text('Apply'), a:has-text('Apply')"
            )

            if not apply_btn:
                if not auto_submit:
                    await page.wait_for_event("close", timeout=0)
                return {
                    "status": "no_apply_button",
                    "url": job_url,
                    "message": "No Apply button was found.",
                }

            btn_text = (await apply_btn.inner_text()).strip().lower()

            # ------------------------------------------------------------------
            # PATH A: Non-Easy Apply (External Company Career Portal)
            # ------------------------------------------------------------------
            if "easy apply" not in btn_text:
                if auto_submit:
                    return {"status": "external_manual_required", "url": job_url,
                            "message": "External career portals are never submitted automatically."}
                ext_page = None
                try:
                    async with context.expect_page(timeout=8000) as new_page_info:
                        await apply_btn.click()
                    ext_page = await new_page_info.value
                except Exception:
                    ext_page = page  # Redirected in the same tab

                await ext_page.bring_to_front()
                await ext_page.wait_for_load_state("domcontentloaded", timeout=25000)
                await ext_page.wait_for_timeout(2500)

                filled = await _autofill_external_portal(ext_page, answers, resume_path)
                portal_url = ext_page.url
                await ext_page.wait_for_event("close", timeout=0)

                return {
                    "status": "external_review_closed",
                    "portal_url": portal_url,
                    "auto_filled": filled,
                    "message": "External application was pre-filled for manual review. No submission was performed automatically; verify the status yourself.",
                }

            # ------------------------------------------------------------------
            # PATH B: LinkedIn Easy Apply Modal
            # ------------------------------------------------------------------
            await apply_btn.click()
            await page.wait_for_timeout(2000)

            if resume_path and Path(resume_path).expanduser().is_file():
                file_input = await page.query_selector("input[type='file']")
                if file_input:
                    await file_input.set_input_files(str(Path(resume_path).expanduser().resolve()))

            for _ in range(12):
                if not await _application_form(page):
                    return {"status": "form_not_found", "url": job_url,
                            "message": "The Easy Apply form did not open; nothing was submitted."}
                filled, missing = await _autofill_easy_apply_step(page, answers)
                filled_questions.extend(filled)
                await page.wait_for_timeout(1000)

                if auto_submit and missing:
                    return {"status": "questions_needed", "url": job_url, "questions": missing,
                            "filled": filled_questions, "message": "Supply answers for these questions; nothing was submitted."}

                submit_btn = await _application_button(page, ("Submit application",))
                if submit_btn and auto_submit:
                    errors = await page.query_selector_all("div.jobs-easy-apply-modal .artdeco-inline-feedback--error")
                    if errors:
                        return {"status": "validation_failed", "url": job_url,
                                "message": "LinkedIn reported a validation error; nothing was submitted."}
                    await submit_btn.click()
                    await page.wait_for_timeout(2000)
                    confirmation = await page.query_selector(
                        "div.jobs-easy-apply-modal :text('Your application was sent'), "
                        "div.jobs-easy-apply-modal :text('Application sent'), "
                        "div.jobs-easy-apply-modal :text('application was sent'), "
                        "div.jobs-easy-apply-modal :text('Applied')"
                    )
                    if confirmation or not await _application_form(page):
                        return {"status": "submitted", "url": job_url, "filled": filled_questions,
                                "message": "LinkedIn confirmed the application was submitted."}
                    return {"status": "submission_unconfirmed", "url": job_url, "filled": filled_questions,
                            "message": "Submit was clicked but no confirmation was visible; verify your LinkedIn application status."}
                if submit_btn:
                    await page.wait_for_event("close", timeout=0)
                    return {
                        "status": "review_closed",
                        "url": job_url,
                        "message": "Easy Apply was prepared for manual review. No submission was performed automatically; verify the status yourself.",
                    }

                review_btn = await _application_button(page, ("Review your application", "Review"))
                if review_btn:
                    await review_btn.click()
                    await page.wait_for_timeout(1500)
                    continue

                next_btn = await _application_button(page, ("Continue to next step", "Next"))
                if next_btn:
                    await next_btn.click()
                    await page.wait_for_timeout(1500)
                    if not await _application_form(page):
                        return {"status": "form_closed", "url": job_url, "message": "The form closed; nothing was submitted."}
                    error_msg = await page.query_selector("div.jobs-easy-apply-modal .artdeco-inline-feedback--error")
                    if error_msg and auto_submit:
                        return {"status": "validation_failed", "url": job_url, "filled": filled_questions,
                                "message": "LinkedIn reported a validation error; nothing was submitted."}
                    if error_msg:
                        await page.wait_for_event("close", timeout=0)
                        return {
                            "status": "manual_review_closed",
                            "url": job_url,
                            "message": "A screening question needs attention. The browser was left for manual review; no submission was performed automatically.",
                        }
                    continue

                break

            if auto_submit:
                return {"status": "incomplete", "url": job_url, "filled": filled_questions,
                        "message": "Could not reach the final submit button; nothing was submitted."}
            await page.wait_for_event("close", timeout=0)
            return {
                "status": "review_closed",
                "url": job_url,
                "message": "The application was left for manual review. No submission was performed automatically.",
            }
        finally:
            await context.close()
            if browser is not context:
                await browser.close()



def run_linkedin_login():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            headless=False,
            locale="en-US",
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(f"{LINKEDIN_BASE_URL}/login?trk=guest_homepage-basic_nav-header-signin")
        input("Log into LinkedIn in Chromium, wait for your feed to load, then press Enter...")
        context.close()
    print(f"Saved persistent profile to {PROFILE_DIR}")

if __name__ == "__main__":
    if "--login" in sys.argv:
        run_linkedin_login()
    else:
        mcp.run(transport="stdio")
