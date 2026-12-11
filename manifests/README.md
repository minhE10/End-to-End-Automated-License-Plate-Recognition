# Metadata bàn giao

[data-v1/](data-v1/) chứa manifest/charset/checksum thật từ các ZIP đã khôi phục trên Kaggle.
[kaggle-datasets.json](data-v1/kaggle-datasets.json) giữ URL và version dataset đã xử lý;
null nghĩa là chưa được cung cấp, không được suy ra từ version nguồn CCPD2019.

Ảnh, ZIP, source inventory với tên ảnh mã hóa biển số và annotation test không được commit.
Data/split manifests ở đây chỉ chứa ID, đường dẫn artifact tương đối, checksum và cấu hình split.
Giới hạn nguồn: hash bản mirror Kaggle không chứng minh byte-identical với phân phối gốc.
