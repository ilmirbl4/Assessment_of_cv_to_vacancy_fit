"""Selenium checks against the built React client and an isolated FastAPI server."""

import json
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.conftest import ROOT, create_seeker, eventually
from tests.data import ADMIN, EMAIL, PASSWORD, RU_TEXT, docx, vacancy

pytestmark = pytest.mark.browser
BROWSERS = tuple(filter(None, os.environ.get("CVFIT_BROWSERS", "").split(","))) or ("disabled",)
DIST = Path(os.environ.get("CVFIT_FRONTEND_DIST", ROOT / "frontend/dist"))


@contextmanager
def open_browser(name, observe=lambda *args: None):
    if name == "disabled":
        pytest.skip("Selenium запускается при заданном CVFIT_BROWSERS=chrome,firefox,yandex")
    selenium = pytest.importorskip("selenium")
    from selenium import webdriver
    from selenium.common.exceptions import WebDriverException

    browser_binary = os.environ.get(f"CVFIT_{name.upper()}_BINARY")
    driver_binary = os.environ.get(f"CVFIT_{name.upper()}_DRIVER")
    if name == "firefox":
        options = webdriver.FirefoxOptions()
        options.add_argument("-headless")
        service = webdriver.FirefoxService(executable_path=driver_binary)
        constructor = webdriver.Firefox
    elif name in {"chrome", "yandex"}:
        if name == "yandex" and (not browser_binary or not driver_binary):
            pytest.skip("Для Яндекс Браузера задайте CVFIT_YANDEX_BINARY и CVFIT_YANDEX_DRIVER")
        options = webdriver.ChromeOptions()
        options.add_argument("--headless")
        options.add_argument("--window-size=1280,720")
        service = webdriver.ChromeService(executable_path=driver_binary)
        constructor = webdriver.Chrome
    else:
        pytest.fail(f"Неизвестный браузер: {name}")
    if browser_binary:
        options.binary_location = browser_binary
    try:
        driver = constructor(options=options, service=service)
    except WebDriverException as exc:
        pytest.skip(f"Драйвер {name} не запустился: {exc.msg.splitlines()[0]}")
    try:
        driver.set_window_size(1280, 720)
        viewport = driver.execute_script(
            "return [innerWidth,innerHeight,outerWidth,outerHeight,screen.width,screen.height]"
        )
        driver.set_window_size(1280 + viewport[2] - viewport[0], 720 + viewport[3] - viewport[1])
        if name == "chrome":
            driver.execute_cdp_cmd(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": 1280,
                    "height": 720,
                    "screenWidth": 1280,
                    "screenHeight": 720,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
        version = driver.capabilities
        observe("browser", f"{name} {version.get('browserVersion')}")
        observe("selenium", selenium.__version__)
        observe(
            "driver",
            version.get("moz:geckodriverVersion")
            or version.get("chrome", {}).get("chromedriverVersion", "").split(" ")[0],
        )
        observe("viewport_screen", driver.execute_script("return [innerWidth,innerHeight,screen.width,screen.height]"))
        driver.set_page_load_timeout(30)
        yield driver
    finally:
        driver.quit()


@pytest.fixture(params=BROWSERS)
def browser(request, record_property):
    with open_browser(request.param, record_property) as driver:
        yield driver


@pytest.fixture
def web_stand(browser, make_stand):
    if not (DIST / "index.html").is_file():
        pytest.skip("Соберите frontend командой npm run build")
    from starlette.applications import Starlette
    from starlette.responses import FileResponse
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles
    from uvicorn import Config, Server

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        with make_stand(base_url=url) as stand:
            stand.use_vacancies(13)

            async def index(_request):
                return FileResponse(DIST / "index.html")

            ui = Starlette(
                routes=[
                    Mount("/assets", app=StaticFiles(directory=DIST / "assets")),
                    Route("/{path:path}", index),
                ]
            )

            async def dispatch(scope, receive, send):
                app = stand.app if scope["path"].startswith("/api/") else ui
                await app(scope, receive, send)

            server = Server(Config(dispatch, lifespan="off", access_log=False, log_level="warning"))
            task = stand.client.portal.start_task_soon(server.serve, [listener])
            try:
                eventually(lambda: server.started, bool)
                yield stand, url
            finally:
                server.should_exit = True
                task.result(timeout=10)


def find(driver, strategy, locator, visible=True):
    from selenium.common.exceptions import StaleElementReferenceException
    from selenium.webdriver.support.ui import WebDriverWait

    return WebDriverWait(driver, 10, poll_frequency=0.1, ignored_exceptions=[StaleElementReferenceException]).until(
        lambda d: next((el for el in d.find_elements(strategy, locator) if not visible or el.is_displayed()), False),
        f"Не появился элемент {locator}",
    )


def css(driver, locator, visible=True):
    return find(driver, "css selector", locator, visible)


def by_text(driver, tag, text):
    return find(driver, "xpath", f"//{tag}[normalize-space(.)='{text}']")


def click_element(driver, element):
    driver.execute_script("arguments[0].scrollIntoView({block:'center', inline:'nearest'})", element)
    element.click()


def click(driver, text, *, dialog=False):
    from selenium.webdriver.support.ui import WebDriverWait

    scope = "//*[@role='dialog']" if dialog else ""
    target = f"{scope}//button[normalize-space(.)='{text}']"
    button = WebDriverWait(driver, 10, poll_frequency=0.1).until(
        lambda current: next(
            (el for el in current.find_elements("xpath", target) if el.is_displayed() and el.is_enabled()), False
        ),
        f"Кнопка «{text}» недоступна",
    )
    click_element(driver, button)


def ui_login(driver, email=EMAIL, password=PASSWORD):
    css(driver, 'input[type="email"]').send_keys(email)
    css(driver, 'input[type="password"]').send_keys(password)
    click(driver, "Войти")


def ready_file(driver, path, selector='[data-testid="resume-input"]'):
    css(driver, selector, visible=False).send_keys(str(path))
    if selector == '[data-testid="resume-replace-input"]':
        click(driver, "Заменить резюме", dialog=True)
    by_text(driver, "p", path.name)
    find(driver, "xpath", "//*[@role='status' and contains(.,'Резюме обработано и готово')]")
    find(driver, "xpath", "//p[contains(.,'Загружено')]")


def cards(driver, expected):
    from selenium.webdriver.support.ui import WebDriverWait

    expected_paths = [f"/vacancies/{item}" for item in expected]

    def current_page(current):
        return current.execute_script("""
            return [...document.querySelectorAll('h3 a[href^="/vacancies/"]')]
                .filter(link => link.checkVisibility())
                .map(link => link.pathname);
        """)

    WebDriverWait(driver, 10, poll_frequency=0.1).until(
        lambda current: current_page(current) == expected_paths,
        f"Ожидались карточки страницы {expected_paths}",
    )


def test_UI_01_matching_detail_favorite(web_stand, browser, tmp_path):
    stand, url = web_stand
    create_seeker(stand)
    browser.get(url + "/login")
    ui_login(browser)
    by_text(browser, "h1", "Подбор вакансий")
    by_text(browser, "a", "Личный кабинет").click()
    by_text(browser, "h1", "Личный кабинет")
    file = tmp_path / "synthetic.docx"
    resume_text = RU_TEXT.replace("SQL-запросы", "SQL-запросы <b>текст</b> " + "Я" * 250)
    file.write_bytes(docx(resume_text))
    ready_file(browser, file)

    by_text(browser, "a", "Подобрать вакансии").click()
    css(browser, 'input[name="min_salary"]').send_keys("50000")
    click(browser, "Подобрать вакансии")
    cards(browser, ["v010", "v013", "v012", "v011", "v009", "v008", "v007", "v006", "v005", "v004"])
    for vacancy_id, salary in [("v008", "до 90 000 ₽"), ("v007", "от 70 000 ₽"), ("v010", "70 000 – 90 000 ₽")]:
        row = find(browser, "xpath", f"//li[.//a[@href='/vacancies/{vacancy_id}']]")
        assert salary in row.text.replace("\xa0", " ")
        assert "Учебный работодатель" in row.text
    assert "100%" in find(browser, "xpath", "//li[.//a[@href='/vacancies/v010']]").text
    css(browser, '[aria-label="Страница 2"]').click()
    cards(browser, ["v001"])
    assert css(browser, '[aria-label="Страница 2"]').get_attribute("aria-current") == "page"
    by_text(browser, "a", "Тестовая вакансия v001").click()
    by_text(browser, "h1", "Тестовая вакансия v001")
    table = find(browser, "xpath", "//table[caption[contains(.,'Требования вакансии')]]")
    assert [th.text for th in table.find_elements("css selector", "th")] == [
        "№",
        "Требование",
        "Цитата из резюме",
        "Статус",
    ]
    assert [
        row.find_elements("css selector", "td")[-1].text for row in table.find_elements("css selector", "tbody tr")
    ] == [
        "Покрыто",
        "Частично покрыто",
        "Не покрыто",
    ]
    assert len(table.find_elements("css selector", "q")) == 2
    assert "Частично подтверждено" in table.text
    for quote in table.find_elements("css selector", "q"):
        assert quote.get_property("textContent") in resume_text
        assert not quote.find_elements("css selector", "b")
        assert browser.execute_script(
            "const q=arguments[0];return q.scrollWidth<=q.clientWidth && q.scrollHeight<=q.clientHeight", quote
        )
    assert "<b>текст</b>" in table.text
    assert by_text(browser, "a", "Перейти в личный кабинет").get_attribute("href") == url + "/profile"
    assert css(browser, 'a[href^="https://trudvsem.ru/vacancy/card/"]').get_attribute("href").endswith("/v001")
    click(browser, "Добавить в избранное")
    by_text(browser, "button", "В избранном")
    by_text(browser, "a", "Избранное").click()
    by_text(browser, "h1", "Избранное")
    by_text(browser, "a", "Тестовая вакансия v001")
    stand.use_vacancies(0)
    browser.refresh()
    item = css(browser, 'li[data-inactive="true"]')
    assert "Снята с публикации" in item.text
    assert item.value_of_css_property("background-color") in {"rgb(238, 240, 243)", "rgba(238, 240, 243, 1)"}
    click(browser, "Удалить из избранного")
    by_text(browser, "h2", "Избранное пусто")


def test_UI_02_no_resume_invalid_file_and_no_matches(web_stand, browser, tmp_path):
    stand, url = web_stand
    create_seeker(stand)
    browser.get(url + "/login")
    ui_login(browser)
    click(browser, "Подобрать вакансии")
    find(browser, "xpath", "//*[contains(text(),'Для подбора вакансий загрузите резюме')]")
    by_text(browser, "a", "Загрузить резюме").click()
    by_text(browser, "h1", "Личный кабинет")
    bad_file = tmp_path / "invalid.txt"
    bad_file.write_text("invalid")
    css(browser, '[data-testid="resume-input"]', visible=False).send_keys(str(bad_file))
    find(browser, "xpath", "//*[@role='alert' and contains(.,'DOCX') and contains(.,'PDF')]")
    first = tmp_path / "old.docx"
    first.write_bytes(docx())
    ready_file(browser, first)
    file = tmp_path / "new.docx"
    file.write_bytes(docx())
    ready_file(browser, file, '[data-testid="resume-replace-input"]')

    by_text(browser, "a", "Подобрать вакансии").click()
    click(browser, "Подобрать вакансии")
    cards(browser, ["v010", "v013", "v012", "v011", "v009", "v008", "v007", "v006", "v005", "v004"])
    css(browser, '[aria-label="Страница 2"]').click()
    cards(browser, ["v003", "v002", "v001"])
    no_pay = find(browser, "xpath", "//li[.//a[@href='/vacancies/v003']]")
    assert "Зарплата не указана" in no_pay.text
    assert "23.08.2026" in no_pay.text
    css(browser, 'input[name="min_salary"]').send_keys("10000000")
    click(browser, "Подобрать вакансии")
    by_text(browser, "h2", "Ничего не найдено")
    find(browser, "xpath", "//*[contains(text(),'Попробуйте изменить фильтры')]")
    assert not browser.find_elements("css selector", "h3 a[href^='/vacancies/']")


def test_UI_03_password_recovery(web_stand, browser):
    stand, url = web_stand
    create_seeker(stand)
    browser.get(url + "/login")
    by_text(browser, "a", "Забыли пароль?").click()
    by_text(browser, "h1", "Восстановление пароля")
    css(browser, 'input[type="email"]').send_keys(EMAIL)
    click(browser, "Отправить ссылку")
    browser.get(stand.mail.link(EMAIL, "/reset-password"))
    by_text(browser, "h1", "Новый пароль")
    new_password = "ResetSynthetic123"  # noqa: S105
    css(browser, 'input[name="password"]').send_keys(new_password)
    css(browser, 'input[name="confirm"]').send_keys(new_password)
    click(browser, "Сохранить пароль")
    by_text(browser, "h1", "Пароль изменён")
    by_text(browser, "a", "Войти").click()
    ui_login(browser, password=new_password)
    by_text(browser, "h1", "Подбор вакансий")


def test_UI_04_admin_dashboards(web_stand, browser):
    stand, url = web_stand
    browser.get(url + "/login")
    ui_login(browser, ADMIN)
    by_text(browser, "h1", "Администрирование")
    find(browser, "xpath", "//table[caption[contains(.,'Запуски сбора данных за последние 30 суток')]]")
    run_link = css(browser, 'table a[href*="?batch="]')
    run_link.click()
    by_text(browser, "h2", "Индекс стабильности популяции (PSI)")
    assert "/admin/drift/data?batch=" in browser.current_url
    click_element(browser, by_text(browser, "a", "Скорость подбора"))
    find(browser, "xpath", "//*[contains(text(),'Подборов за 30 суток')]")
    click_element(browser, css(browser, 'a[href="/admin/drift"]'))
    by_text(browser, "h2", "Индекс стабильности популяции (PSI)")
    assert "Эталон" in css(browser, "main").text
    for path in ("/admin/drift/model", "/admin/drift/feedback"):
        click_element(browser, css(browser, f'a[href^="{path}"]'))
        find(browser, "xpath", "//*[contains(text(),'эталон') or contains(text(),'Эталон')]")
        assert urlsplit(browser.current_url).path == path

    create_seeker(stand)
    browser.delete_all_cookies()
    browser.get(url + "/login")
    ui_login(browser)
    by_text(browser, "h1", "Подбор вакансий")
    browser.get(url + "/admin/collection")
    by_text(browser, "h1", "Доступ запрещён")


def test_UI_05_monitoring_warning_boundaries(web_stand, browser, monkeypatch):
    stand, url = web_stand
    monitor = stand.app.state.container.monitoring
    original = monitor.dashboard
    overrides = {"psi": 0.19, "auc": 0.59, "p": 0.051, "favorite_count": 51}

    async def case(*args):
        data = await original(*args)
        indicator = data["indicators"][0]
        indicator.update(status="ready", reason=None, psi=overrides["psi"])
        day = "2026-12-01"
        data["adversarial"].update(
            roc_auc=overrides["auc"],
            status="ready",
            reason=None,
            periods=[{"from": day, "to": day, "roc_auc": overrides["auc"]}],
        )
        data["model_scores"].update(
            status="ready",
            p_value=overrides["p"],
            statistic=0.4,
            reference=[{"bin": "0…1", "share": 1.0}],
            current=[{"bin": "0…1", "share": 1.0}],
        )
        n = overrides["favorite_count"]
        data["favorite_rate"].update(
            status="ready",
            reference_share=0.55,
            days=[{"date": day, "runs": 100, "runs_with_favorite": n, "share": n / 100}],
        )
        return data

    monkeypatch.setattr(monitor, "dashboard", case)
    browser.get(url + "/login")
    ui_login(browser, ADMIN)
    by_text(browser, "h1", "Администрирование")

    def warning(section, heading, locator):
        browser.get(url + "/admin/drift/" + section)
        find(browser, "xpath", heading)
        elements = browser.find_elements("xpath", locator)
        return any(el.is_displayed() for el in elements)

    heading = "//*[normalize-space(text())='Индекс стабильности популяции (PSI)']"
    psi_row = "//tr[@data-drift='warning']"
    auc_alert = "//*[@role='status' and contains(@class,'bg-warning-soft') and contains(.,'ROC-AUC')]"
    for value, expected in ((0.19, False), (0.20, False), (0.21, True)):
        overrides["psi"] = value
        assert warning("data", heading, psi_row) is expected
        assert not browser.find_elements("xpath", auc_alert)
    overrides["psi"] = 0.19
    for value, expected in ((0.59, False), (0.60, False), (0.61, True)):
        overrides["auc"] = value
        assert warning("data", heading, auc_alert) is expected
        assert not browser.find_elements("xpath", psi_row)
    for value, expected in ((0.051, False), (0.05, False), (0.049, True)):
        overrides["p"] = value
        assert (
            warning(
                "model",
                "//*[normalize-space(text())='Статистика D']",
                "//*[@role='status' and contains(@class,'bg-warning-soft') and contains(.,'Колмогорова')]",
            )
            is expected
        )
    for count, expected in ((51, False), (50, False), (49, True)):
        overrides["favorite_count"] = count
        assert (
            warning(
                "feedback",
                "//*[normalize-space(text())='Доля подборов с добавлением в избранное']",
                "//*[@role='status' and contains(@class,'bg-warning-soft') and contains(.,'снизилась')]",
            )
            is expected
        )


def test_UI_06_collected_shift_reaches_dashboard(web_stand, browser, record_property):
    stand, url = web_stand
    folder = Path(stand.settings.incremental_vacancies_dir)
    controller = stand.app.state.container.controller

    async def collect():
        await controller.start()
        return await controller.current

    browser.get(url + "/login")
    ui_login(browser, ADMIN)
    by_text(browser, "h1", "Администрирование")
    for shifted in (False, True):
        label = "shifted" if shifted else "control"
        overrides = (
            {"category": {"specialisation": "Новая профессия"}, "requirements": "Новый навык"} if shifted else {}
        )
        source = folder / f"{label}.json"
        source.write_text(
            json.dumps(
                {
                    "vacancies": [vacancy(n, prefix=label, **overrides) for n in range(1, 41)],
                }
            )
        )
        assert stand.client.portal.call(collect)
        batch = stand.sql("SELECT run_id::text FROM source_batch WHERE file_name=$1 AND complete", source.name)
        assert stand.sql("SELECT count(*) FROM feature_observation WHERE batch_id=$1", batch) == 40
        day = stand.sql(
            "SELECT min(observed_at AT TIME ZONE 'Europe/Moscow')::date FROM feature_observation WHERE batch_id=$1",
            batch,
        )
        browser.get(url + f"/admin/drift/data?batch={batch}&from={day}&to={day}")
        by_text(browser, "h2", "Индекс стабильности популяции (PSI)")
        status = browser.find_elements("css selector", 'tr[data-drift="warning"]')
        auc = browser.find_elements(
            "xpath", "//*[@role='status' and contains(.,'ROC-AUC') and contains(.,'превышает')]"
        )
        record_property(f"{label}_warning_rows", [row.text for row in status])
        assert bool(status) is shifted
        assert bool(auc) is shifted


def test_UI_partial_coverage_requires_manual_review(web_stand, browser):
    stand, url = web_stand
    block = "Подходит высшее или среднее профессиональное образование"
    review = {"reason": "education_alternative", "text": block, "start_char": 0, "end_char": len(block)}
    stand.sql(
        """UPDATE vacancy_requirement r SET review=$1 FROM vacancy v
        WHERE v.id=r.vacancy_id AND v.source_id='v010'""",
        review,
        method="execute",
    )
    from tests.conftest import login, upload_ready

    create_seeker(stand)
    login(stand.client)
    upload_ready(stand.client)
    browser.get(url + "/login")
    ui_login(browser)
    by_text(browser, "h1", "Подбор вакансий")
    browser.get(url + "/vacancies/v010")
    by_text(browser, "q", block)
    by_text(browser, "td", "Требует ручной проверки")
    by_text(browser, "h2", "Соответствие резюме")
    by_text(browser, "p", "Недостаточно данных")
    assert "Не оценено:" in css(browser, "body").text
    assert not browser.find_elements("xpath", "//a[normalize-space(.)='Загрузить резюме']")
    assert not browser.find_elements("css selector", '[role="progressbar"]')
