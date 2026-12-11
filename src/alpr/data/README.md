# data

Chủ sở hữu: A. Đã có parser (`ccpd.py`), charset/CTC target checks (`charset.py`),
crop/preprocessing (`preprocessing.py`), conservative dedup/group split (`splitting.py`),
source audit (`audit.py`), exporter (`prepare.py`) và portable loader (`loading.py`).

Chạy theo [hướng dẫn Kaggle](../../../docs/plan/A-kaggle-quickstart.md).
Code có synthetic tests. Hai ZIP thật đã được kiểm checksum/inventory và sample loading phía A;
xem [bằng chứng](../../../reports/data-v1/local-verification.json). QA100 được khôi phục từ xác nhận
và log cũ, có audit. G1 vẫn chờ xác nhận tài khoản/người nhận và version dataset nhóm.
Runtime chỉ dùng pixel preprocessing, không import parser hay đọc annotation.
