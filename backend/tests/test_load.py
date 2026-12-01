"""Opt-in browser latency diagnostic at 100,000 synthetic active vacancies."""

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier

import pytest

from tests.conftest import create_seeker, login, upload_ready
from tests.test_browser import browser, by_text, css, open_browser, web_stand  # noqa: F401

pytestmark = pytest.mark.load

MEASURE = """
const [target, selector] = arguments;
const visible = () => {
    const element = document.querySelector(selector);
    if (!element || !element.checkVisibility()) return false;
    const rect = element.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0 && rect.bottom > 0 && rect.top < innerHeight;
};
window.cvfitElapsed = null;
target.addEventListener('click', () => {
    const start = performance.now();
    const check = () => {
        if (visible()) window.cvfitElapsed = performance.now() - start;
        else requestAnimationFrame(check);
    };
    requestAnimationFrame(check);
}, {once:true, capture:true});
"""


def measure(driver, element, selector, barrier=None):
    from selenium.webdriver.support.ui import WebDriverWait

    driver.execute_script(MEASURE, element, selector)
    if barrier:
        barrier.wait(timeout=45)
    element.click()
    WebDriverWait(driver, 10, poll_frequency=0.1).until(
        lambda d: d.execute_script("return typeof window.cvfitElapsed === 'number'"), "Целевой экран не появился"
    )
    return driver.execute_script("return window.cvfitElapsed")


def journey(driver, base_url, barrier):
    from selenium.common.exceptions import WebDriverException

    result = {"matching": None, "page": None, "detail": None, "matching_http": None}
    operation = "matching"
    try:
        driver.get(base_url)
        css(driver, 'input[name="min_salary"]').send_keys("80000")
        selection = by_text(driver, "button", "Подобрать вакансии")
        result["matching"] = measure(driver, selection, 'h3 a[href^="/vacancies/"]', barrier)
        result["matching_http"] = driver.execute_script("""
            const entries = performance.getEntriesByName(location.origin + '/api/v1/matching/runs');
            const r = entries.at(-1);
            return r && [performance.timeOrigin + r.requestStart, performance.timeOrigin + r.responseEnd];
        """)
        operation = "page"
        page = css(driver, '[aria-label="Страница 2"]')
        current = css(driver, 'h3 a[href^="/vacancies/"]').get_dom_attribute("href")
        driver.execute_script("arguments[0].scrollIntoView({block:'center'})", page)
        second_page = 'body:has([aria-label="Страница 2"][aria-current="page"])'
        result["page"] = measure(driver, page, f'{second_page} h3 a[href^="/vacancies/"]:not([href="{current}"])')
        operation = "detail"
        first = css(driver, 'h3 a[href^="/vacancies/"]')
        selected = first.get_dom_attribute("href")
        result["detail"] = measure(
            driver,
            first,
            f'main:has(a[href^="https://trudvsem.ru/"][href$="/{selected.rsplit("/", 1)[-1]}"]) h1',
        )
        assert driver.current_url.endswith(selected)
    except (WebDriverException, AssertionError, RuntimeError) as exc:
        result["failure"] = f"{operation}: {type(exc).__name__}"
    return result


def max_overlap(results):
    edges = [
        edge
        for row in results
        if row["matching_http"]
        for edge in [(row["matching_http"][0], 1), (row["matching_http"][1], -1)]
    ]
    active = maximum = 0
    for _, change in sorted(edges):
        active += change
        maximum = max(maximum, active)
    return maximum


@pytest.mark.skipif(os.environ.get("CVFIT_LOAD") != "1", reason="Укажите CVFIT_LOAD=1 для нагрузочной диагностики")
def test_PERF_01_browser_load(browser, web_stand, record_property, tmp_path):  # noqa: F811
    stand, url = web_stand
    sql = Path(__file__).with_name("load_seed.sql").read_text()
    stand.sql(sql, method="execute")
    assert stand.sql("SELECT count(*) FROM vacancy WHERE is_active") == 100_000
    distribution = [
        dict(row)
        for row in stand.sql(
            """SELECT region_code,salary_max,count(*) AS vacancies FROM vacancy
            WHERE is_active GROUP BY 1,2 ORDER BY 1,2""",
            method="fetch",
        )
    ]
    with ExitStack() as stack:
        drivers = [browser, *(stack.enter_context(open_browser("chrome")) for _ in range(9))]
        for number, driver in enumerate(drivers, start=1):
            email = f"load-{number}@example.test"
            create_seeker(stand, email)
            login(stand.client, email)
            upload_ready(stand.client)
            driver.get(url)
            driver.add_cookie({"name": "session", "value": stand.client.cookies["session"], "path": "/"})
            stand.client.cookies.clear()

        def reset():
            # Drop transient results and keep prepared resumes, model caches and the DB warmed.
            stand.sql("DELETE FROM recommendation_set", method="execute")

        def wave(group):
            reset()
            barrier = Barrier(len(group)) if len(group) > 1 else None
            with ThreadPoolExecutor(max_workers=len(group)) as pool:
                return list(pool.map(lambda driver: journey(driver, url, barrier), group))

        warmup = wave(drivers)
        single = [wave(drivers[:1]) for _ in range(10)]
        concurrent = [wave(drivers) for _ in range(3)]
        report = {
            "active_vacancies": 100_000,
            "distribution": distribution,
            "warmup": warmup,
            "single": single,
            "concurrent": concurrent,
        }
        output = Path(os.environ.get("CVFIT_LOAD_REPORT", str(tmp_path / "load.json")))
        output.write_text(json.dumps(report, indent=2))
        thresholds = {"matching": 1000, "page": 500, "detail": 1000}
        for label, series in (("single", single), ("concurrent", concurrent)):
            flattened = [item for runs in series for item in runs]
            for operation, limit in thresholds.items():
                values = sorted(item[operation] for item in flattened if item[operation] is not None)
                p95 = values[math.ceil(0.95 * len(values)) - 1] if values else None
                record_property(
                    f"{label}_{operation}",
                    json.dumps(
                        {
                            "p95_ms_successful": p95,
                            "successful": len(values),
                            "attempts": len(flattened),
                            "within_limit": sum(value <= limit for value in values),
                        }
                    ),
                )
        record_property("max_http_overlap_per_wave", [max_overlap(wave) for wave in concurrent])
        assert all(not row.get("failure") for series in (single, concurrent) for wave in series for row in wave)
