# PneumoniaMNIST 시험 데이터 출처와 이용 조건

LungLens는 Jiancheng Yang 등 연구진이 공개한 [MedMNIST+](https://zenodo.org/records/10519652)의 PneumoniaMNIST 224 × 224 버전을 사용합니다. 흉부 X선의 원 출처는 [Kermany 등 연구진의 연구](https://doi.org/10.1016/j.cell.2018.02.010)입니다. 데이터셋 구성은 [MedMNIST v2 논문](https://doi.org/10.1038/s41597-022-01721-8)에 설명되어 있습니다.

## 포함한 데이터와 변경 사항

[원본 파일](https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz)에서 공식 시험 이미지 624장(`test_images`)과 해당 라벨(`test_labels`)만 추출해 [web/test_224.npz](web/test_224.npz)로 무손실 압축했습니다. 픽셀값, 라벨과 순서를 그대로 유지했으며 학습·검증 데이터는 포함하지 않았습니다.

## 라이선스

[MedMNIST 공식 안내](https://medmnist.com/)에 따라 이 데이터에는 [크리에이티브 커먼즈 저작자표시 4.0 국제 라이선스(CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)가 적용됩니다. 재배포 시 출처와 라이선스 링크를 유지하고 변경 사항을 밝혀 주세요. 이 안내의 적용 대상은 위 시험 데이터입니다.
