"""Build a self-contained Kaggle notebook from the checked-in data tools.

No network, credentials, GPU or publishing is involved. Rebuild after code edits.
"""
from pathlib import Path
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': text.splitlines(keepends=True)}


def make_bootstrap(files, parent='/kaggle/working'):
    """Use a content-addressed folder and evict old imports in reused kernels."""
    snapshot = hashlib.sha256(json.dumps(files, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()[:12]
    return (
        'from pathlib import Path\nimport sys, json, importlib, importlib.util\n'
        f'CODE_SNAPSHOT = {snapshot!r}\n'
        f'CODE_ROOT = Path({parent!r}) / ("alpr-code-" + CODE_SNAPSHOT)\n'
        f'FILES = {files!r}\n'
        'for relative, content in FILES.items():\n'
        '    path = CODE_ROOT / relative\n'
        '    path.parent.mkdir(parents=True, exist_ok=True)\n'
        '    path.write_text(content, encoding="utf-8")\n'
        '# Importing an updated notebook does not invalidate sys.modules.\n'
        'for module_name in list(sys.modules):\n'
        '    if module_name == "alpr" or module_name.startswith("alpr."):\n'
        '        del sys.modules[module_name]\n'
        'for variable in ("audit", "inspect_source", "previews", "BASE", "mount", "RUN_PREPARATION"):\n'
        '    globals().pop(variable, None)\n'
        'source_path = str(CODE_ROOT / "src")\n'
        'sys.path[:] = [source_path] + [p for p in sys.path if p != source_path]\n'
        'importlib.invalidate_caches()\n'
        'missing = [name for name in ["numpy", "PIL", "jsonschema"] if importlib.util.find_spec(name) is None]\n'
        'if missing:\n'
        '    raise RuntimeError(f"Missing dependencies {missing}; install requirements-data.txt before continuing")\n'
        'from alpr.data import audit as _audit_module\n'
        'if not Path(_audit_module.__file__).resolve().is_relative_to(CODE_ROOT.resolve()):\n'
        '    raise RuntimeError("Wrong alpr import path; restart the session and run from the first code cell")\n'
        'print("Code snapshot:", CODE_SNAPSHOT)\n'
        'AUDIT_TOOL_VERSION = _audit_module.TOOL_VERSION\n'
        'print("Audit tool:", _audit_module.TOOL_VERSION)\n'
        'print("Module loaded from:", _audit_module.__file__)\n'
        'print("Code reloaded. Next run source selection, audit, then display in order.")\n')


def build():
    paths = [ROOT / 'src/alpr/__init__.py', ROOT / 'src/alpr/interfaces.py', ROOT / 'src/alpr/cli.py',
             ROOT / 'src/alpr/evaluation/__init__.py', ROOT / 'src/alpr/evaluation/metrics.py']
    paths += sorted((ROOT / 'src/alpr/data').glob('*.py'))
    paths += [ROOT / 'docs/plan/data-contract.json', ROOT / 'docs/plan/templates/charset.example.json',
              ROOT / 'tests/conftest.py', ROOT / 'tests/test_data_a.py', ROOT / 'tests/test_a_workflow.py']
    files = {p.relative_to(ROOT).as_posix(): p.read_text(encoding='utf-8') for p in paths}
    cells = []

    def md(identifier, text):
        cell = markdown(textwrap.dedent(text).strip() + '\n')
        cell['id'] = identifier
        cells.append(cell)

    def py(identifier, text):
        cell = code(textwrap.dedent(text).strip() + '\n')
        cell['id'] = identifier
        cells.append(cell)

    md('a-intro', '''
        # Người A — CCPD2019 trên Kaggle: từ archive đến bàn giao

        **Bản thống nhất A-KAGGLE-1.0.** Chỉ cần notebook này và Input
        `binh234/ccpd2019` chứa `CCPD2019.tar.xz`. Chọn **Accelerator: None**.
        Code/schema/kiểm thử được nhúng sẵn; không cần GitHub token hoặc Internet để chạy các cell.

        Quy trình: cấu hình → tự kiểm thử → xem mẫu nguồn → chọn pool Base cố định → parser/dedup/split
        → nhãn YOLO và GT crops → kiểm tra toàn vẹn → QA100 → biên bản và hai ZIP riêng.

        Trước **Run All**, điền `SOURCE_VERSION` đúng phiên bản Dataset đang gắn ở cell cấu hình.
        Các trường xác nhận nguồn, QA và người nhận giữ trạng thái chưa xác nhận cho đến khi kiểm thật.
        Notebook không tự upload/publish, không huấn luyện model và không điền kết quả model giả.

        Archive đã đọc được 6 mẫu trong lần làm việc trước; việc đó chưa chứng minh bản sao giống byte
        với phân phối gốc. Notebook đo SHA256 của archive Kaggle và ghi rõ giới hạn này.
    ''')
    py('a-bootstrap', make_bootstrap(files))
    md('a-config-help', '''
        ## 1. Cấu hình duy nhất

        Giữ quota tối thiểu 5000/500/500 cho tiến độ hiện tại. Pool 10000 được chọn theo hash có seed
        trên **toàn bộ Base**, không lấy riêng các ảnh đầu archive. Nếu đổi nguồn/quota/pool sau khi đã
        chốt dữ liệu, dùng `RELEASE_ID` mới để bảo toàn bản đã giao B/C.
    ''')
    py('a-config', '''
        from pathlib import Path
        SOURCE_URL = "https://www.kaggle.com/datasets/binh234/ccpd2019"
        SOURCE_VERSION = ""  # BẮT BUỘC: điền phiên bản thật trên Kaggle, ví dụ ghi '1' nếu đang dùng Version 1
        SOURCE_OVERRIDE = None  # thường giữ None; hoặc đường dẫn mount thực tế của dataset
        RELEASE_ID = "alpr-data-v1"
        WORK_ROOT = Path("/kaggle/working/alpr_A")
        TARGET_COUNTS = {"train": 5000, "dev": 500, "test": 500}
        POOL_SIZE = 10000
        MIN_FREE_GIB = 8
        PREVIEW_MODE = False  # dành cho kiểm thử code; dữ liệu thật giữ False
        SOURCE_REVIEWED = False  # chỉ True sau khi kiểm nguồn/version/license và giới hạn mirror
        REVIEWER_NAME = ""  # tên người kiểm tra QA
        RECIPIENT_NAME = ""  # người B nhận bàn giao
        RECIPIENT_CONFIRMED = False  # chỉ True sau khi B chạy smoke và xác nhận
        UPSTREAM_COMMIT = "02aaea15137c4d2fe662e57d257c6822356e9304"  # pin tài liệu CCPD; không chứng minh mirror giống byte
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        POOL_ROOT = WORK_ROOT / f"source-pool-{POOL_SIZE}"
        OUTPUT = WORK_ROOT / RELEASE_ID
        EXPORTS = WORK_ROOT / "exports" / RELEASE_ID
        CONTRACT = CODE_ROOT / "docs/plan/data-contract.json"
        print("Working directory:", WORK_ROOT)
    ''')
    md('a-source-help', '''
        ## 2. Tìm Input và kiểm tra dung lượng

        Source nằm ở `/kaggle/input` và chỉ được đọc. Mọi file sinh ra nằm trong `WORK_ROOT`.
        Archive không được giải nén toàn bộ. Nếu session đã có checkpoint, các bước hoàn tất sẽ được dùng lại.
    ''')
    py('a-discover', '''
        import shutil
        candidates = [Path("/kaggle/input/ccpd2019"), Path("/kaggle/input/datasets/binh234/ccpd2019")]
        mount = Path(SOURCE_OVERRIDE) if SOURCE_OVERRIDE else next((p for p in candidates if p.is_dir()), None)
        if mount is None or not mount.is_dir():
            raise RuntimeError("Chưa tìm thấy mount CCPD2019. Gắn Input hoặc điền SOURCE_OVERRIDE.")
        archives = list(mount.rglob("CCPD2019.tar.xz"))
        if len(archives) != 1:
            raise RuntimeError(f"Cần đúng một CCPD2019.tar.xz; tìm được {archives}. Kiểm tra SOURCE_OVERRIDE.")
        ARCHIVE = archives[0]
        print("Source:", mount)
        print("Archive:", ARCHIVE, "bytes:", ARCHIVE.stat().st_size)
        print("Workspace free GiB:", round(shutil.disk_usage(WORK_ROOT).free / 1024**3, 2))
        if not SOURCE_VERSION.strip():
            raise ValueError("Điền SOURCE_VERSION đúng phiên bản Dataset đang gắn, rồi chạy lại từ cell cấu hình.")
    ''')
    md('a-check-help', '''
        ## 3. Tự kiểm thử công cụ

        Chạy fixture tổng hợp cho parser, lỗi annotation, hash, split, crop, charset, metric, checkpoint
        và đóng gói. Đây là kiểm thử code; QA100 ảnh thật ở bước sau vẫn cần người kiểm độc lập.
    ''')
    py('a-selfcheck', '''
        from alpr.data.workflow import run_selfchecks
        selfchecks = run_selfchecks(CODE_ROOT, WORK_ROOT, CODE_SNAPSHOT)
        print(selfchecks)
    ''')
    md('a-preview-help', '''
        ## 4. Xem mẫu nguồn

        Nếu còn báo cáo và preview từ lần trước, notebook đọc lại để tiết kiệm thời gian.
        Nếu phải quét TAR.XZ, Base có thể nằm sau hơn 124.000 mục. Có tiến độ mỗi 1000 mục;
        không còn giới hạn 5000. Không dừng cell chỉ vì chưa thấy ảnh ngay.
    ''')
    py('a-audit', '''
        from alpr.data.workflow import cached_audit
        audit, audit_dir = cached_audit(mount, WORK_ROOT / "source-audit", SOURCE_URL,
                                        legacy=Path("/kaggle/working/source-audit"))
        print(json.dumps({k:v for k,v in audit.items() if k != "samples"}, ensure_ascii=False, indent=2))
    ''')
    py('a-audit-display', '''
        if "audit" not in globals() or "status" not in audit or "preview_files" not in audit:
            raise RuntimeError("Audit result is missing or stale. Run source selection and audit before display.")
        from IPython.display import display, HTML, FileLink
        from PIL import Image
        print("Audit status:", audit["status"], "; valid samples:", audit["valid_annotations"])
        if not audit["preview_files"]:
            print(json.dumps(audit.get("archive_scan", []), ensure_ascii=False, indent=2))
            raise RuntimeError(audit.get("next_action", "Chưa có ảnh hợp lệ; kiểm source-audit.json."))
        for name in audit["preview_files"][:6]:
            print(name)
            with Image.open(audit_dir / name) as image:
                display(image.copy())
        for sample in audit["samples"][:6]:
            print(sample.get("source_locator"), sample.get("annotation", {}).get("plate_text_nfc"), sample.get("reason", ""))
    ''')
    md('a-pool-help', '''
        ## 5. Tạo pool Base có checkpoint

        Bước này đọc qua toàn bộ archive để chọn pool bằng seed 42 và đo hash archive chính xác.
        Chỉ ảnh được chọn mới được ghi ra đĩa. Sau khi hoàn tất, cache được kiểm hash và dùng lại.

        Nếu ngắt giữa chừng, chạy lại các cell từ đầu: checkpoint giữ ảnh đã ghi và lựa chọn hiện tại.
        **TAR.XZ vẫn phải giải mã lại phần nén phía trước checkpoint**; không thể hứa tiếp tục ngay từ
        byte cũ. Checkpoint chỉ còn dùng được nếu file trong `/kaggle/working` còn hoặc đã được lưu/khôi phục.
    ''')
    py('a-extract', '''
        from alpr.data.source_pool import build_source_pool
        pool_manifest = build_source_pool(ARCHIVE, POOL_ROOT, pool_size=POOL_SIZE,
                                          headroom_bytes=MIN_FREE_GIB * 1024**3)
        BASE = POOL_ROOT / "ccpd_base"
        print({k:v for k,v in pool_manifest.items() if k != "inventory"})
    ''')
    md('a-prepare-help', '''
        ## 6. Parser → dedup/group split → nhãn YOLO và GT crops

        Split theo nhóm chuỗi biển số/ảnh trùng/ứng viên gần trùng, trước crop và augmentation.
        Test được tách riêng. Charset 67 ký tự thật + CTC blank0; crop OCR dùng preprocessing chung
        [1,32,160]. Mẫu lỗi có reason. ID và split đã sinh được giữ khi chạy lại cùng cấu hình.
        Chống near-duplicate chỉ được khẳng định trong pool được chọn.
    ''')
    py('a-prepare', '''
        import platform
        import importlib.metadata
        from alpr.data.workflow import prepare_or_resume
        source_metadata = {
            "archive_sha256": pool_manifest["archive_sha256"],
            "pool_inventory_sha256": pool_manifest["inventory_sha256"],
            "pool_sampling_version": pool_manifest["pool_version"],
            "upstream_commit": UPSTREAM_COMMIT,
            "producer_snapshot": CODE_SNAPSHOT,
            "environment": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ["numpy", "Pillow", "jsonschema"]}},
        }
        prepared = prepare_or_resume(BASE, OUTPUT, CONTRACT, TARGET_COUNTS, POOL_SIZE,
                                      SOURCE_URL, SOURCE_VERSION, source_metadata, preview=PREVIEW_MODE)
        print(json.dumps(prepared, ensure_ascii=False, indent=2))
    ''')
    md('a-verify-help', '''
        ## 7. Kiểm tra đầu ra và smoke20

        Kiểm lại checksum mọi artifact trong data manifest, schema, ID/split, nhãn YOLO,
        crop-parent, coverage và preprocessing. Nếu thất bại, dừng sửa lỗi thay vì bỏ qua ảnh.
    ''')
    py('a-verify', '''
        from alpr.data.delivery import verify_bundle, qa_status, summarize_dataset
        verified = verify_bundle(OUTPUT, CONTRACT)
        print(json.dumps(verified, ensure_ascii=False, indent=2))
        statistics = summarize_dataset(OUTPUT)
        print(json.dumps(statistics, ensure_ascii=False, indent=2))
    ''')
    md('a-qa-help', '''
        ## 8. QA100 — phần người A phải kiểm trực quan

        Danh sách gồm 80 ảnh random train/dev +20 ảnh biển nhỏ; không dùng test làm QA.
        Xem ảnh và đọc text độc lập trước khi so với parser. Nếu không chắc một ký tự hoặc bbox sai,
        ghi nhận lỗi; không bấm đúng để đủ số lượng. Các mẫu không rõ phải được xử lý có phiên bản.

        Đổi `QA_PAGE` từ 0 đến 9, chạy lại cell xem ảnh và widget để kiểm từng nhóm 10 ảnh.
        HTML đầy đủ và các review được lưu trên đĩa; không cần giữ biến trong RAM.
    ''')
    py('a-qa-html', '''
        from alpr.data.delivery import qa_html, save_reviews
        QA_PAGE = 0
        full_report = OUTPUT / "qa-report.html"
        if not full_report.exists():
            full_report.write_text(qa_html(OUTPUT), encoding="utf-8")
        display(HTML(qa_html(OUTPUT, page=QA_PAGE)))
        print("Toàn bộ QA100:", full_report)
        print("Tiến độ:", qa_status(OUTPUT))
    ''')
    py('a-qa-widget', '''
        try:
            import ipywidgets as widgets
        except ImportError:
            print("Không có ipywidgets: dùng cell MANUAL_REVIEWS bên dưới.")
        else:
            qa_rows = json.loads((OUTPUT / "qa-review.json").read_text(encoding="utf-8"))
            selected_rows = qa_rows[QA_PAGE * 10:(QA_PAGE + 1) * 10]
            reviewer_box = widgets.Text(value=REVIEWER_NAME, description="Người kiểm:")
            controls = []
            for row in selected_rows:
                observed = widgets.Text(value=row.get("observed_text", ""), description="Text đọc:", layout=widgets.Layout(width="420px"))
                bbox = widgets.Dropdown(options=[("Chưa kiểm", None), ("Đúng", True), ("Sai", False)], value=row.get("bbox_correct"), description="BBox:")
                controls.append((row["sample_id"], observed, bbox))
            button = widgets.Button(description="Lưu review trang này", button_style="primary")
            feedback = widgets.Output()
            def store_page(_):
                with feedback:
                    feedback.clear_output()
                    reviews = [{"sample_id":identifier, "observed_text":text.value, "bbox_correct":box.value}
                               for identifier,text,box in controls if text.value.strip() and box.value is not None]
                    try:
                        if not reviews:
                            raise ValueError("Chưa có review đầy đủ để lưu.")
                        print(save_reviews(OUTPUT, reviews, reviewer_box.value))
                    except ValueError as error:
                        print(error)
            button.on_click(store_page)
            display(widgets.VBox([reviewer_box] + [widgets.VBox([widgets.HTML(value=f"<code>{identifier}</code>"), text, box])
                                                  for identifier,text,box in controls] + [button, feedback]))
    ''')
    py('a-qa-manual', '''
        # Chỉ dùng khi không có widget. Điền ID và text bạn thực sự đọc trên ảnh.
        MANUAL_REVIEWS = []
        # Ví dụ cấu trúc: {"sample_id":"ID_TRONG_QA", "observed_text":"TEXT_DA_DOC", "bbox_correct":True}
        if MANUAL_REVIEWS:
            print(save_reviews(OUTPUT, MANUAL_REVIEWS, REVIEWER_NAME))
        print("QA hiện tại:", qa_status(OUTPUT))
    ''')
    md('a-handoff-help', '''
        ## 9. Nghiệm thu và đóng gói

        Sau khi kiểm nguồn/version/license, đặt `SOURCE_REVIEWED=True` trong cell dưới. Chỉ xác nhận
        người nhận khi B đã chạy smoke thật. G1 giữ CHƯA ĐẠT nếu thiếu bất kỳ điều kiện nào.
        Việc pin commit tài liệu và hash mirror không đồng nghĩa đã chứng minh mirror giống byte bản gốc.

        Khi đủ điều kiện kiểm nhận, notebook tạo ZIP train/dev cho B/C và ZIP test riêng cho D.
        Giữ notebook/output A private vì nó còn nhãn test. Không upload toàn bộ WORK_ROOT cho B/C.
    ''')
    py('a-finalize', '''
        from alpr.data.delivery import assess_handoff, make_consumer_files
        # Chỉnh các giá trị này sau khi đã kiểm thật; không cần chạy lại scan/prepare.
        # SOURCE_REVIEWED = True
        # RECIPIENT_NAME = "Tên người B"
        # RECIPIENT_CONFIRMED = True
        handoff = assess_handoff(OUTPUT, CONTRACT, selfchecks, SOURCE_VERSION,
                                 source_reviewed=SOURCE_REVIEWED, recipient=RECIPIENT_NAME,
                                 recipient_confirmed=RECIPIENT_CONFIRMED)
        make_consumer_files(OUTPUT, CODE_ROOT, CODE_SNAPSHOT)
        print(json.dumps(handoff, ensure_ascii=False, indent=2))
        if not handoff["ready_for_recipient_smoke"]:
            print("Còn thiếu điều kiện: kiểm minimum/provenance/fixtures/QA trong báo cáo; chưa tạo ZIP bàn giao.")
    ''')
    py('a-export', '''
        from alpr.data.delivery import package_handoff
        if handoff["ready_for_recipient_smoke"]:
            packages = package_handoff(OUTPUT, EXPORTS, handoff)
            print(json.dumps(packages, ensure_ascii=False, indent=2))
            for package in packages.values():
                display(FileLink(package["path"]))
        else:
            print("Chưa đóng gói: hoàn tất QA100 và xác nhận nguồn, rồi chạy lại hai cell cuối.")
        display(FileLink(str(OUTPUT / "handoff-status.json")))
        display(FileLink(str(OUTPUT / "W1_A_to_B.md")))
        print("Báo cáo dữ liệu:", OUTPUT / "preparation-report.json")
    ''')
    md('a-finish', '''
        ## Bàn giao và tiếp tục sau gián đoạn

        - Lưu phiên bản notebook **kèm outputs** sau các mốc quan trọng. Checkpoint trong working
          không bảo đảm tồn tại nếu Kaggle hủy VM; nếu mất file phải khôi phục output đã lưu hoặc chạy lại.
        - Mất kết nối trình duyệt không tự chứng minh kernel đã dừng. Kiểm tra file/report trước khi chạy lại scan.
        - Không dùng nút Run All để kiểm lại một trang QA; chỉ chạy các cell QA và finalize/export tương ứng.
        - B/C dùng **alpr-train-dev.zip** để tạo Dataset team và cùng pin một version. D giữ
          **alpr-test-private.zip** riêng cho đánh giá sau model/config freeze.
        - README.txt, consumer-code, split hash và charset nằm trong gói B/C. B tạo data.yaml với
          mount thực tế; C đọc train/dev-crops.jsonl và dùng preprocessing chung.
        - Gửi code/notebook và báo cáo lên GitHub; ảnh/checkpoint lớn giữ ngoài Git. Không commit nhãn test.
    ''')
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                         'language_info': {'name': 'python'},
                                         'alpr_notebook_version': 'A-KAGGLE-1.0'},
                'nbformat': 4, 'nbformat_minor': 5}
    target = ROOT / 'notebooks/A_data_preparation.ipynb'
    target.parent.mkdir(exist_ok=True)
    target.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))
    print(target.relative_to(ROOT))


if __name__ == '__main__':
    build()
