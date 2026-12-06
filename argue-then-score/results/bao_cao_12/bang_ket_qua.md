# Bảng kết quả cuối (tạo tự động bởi notebook 12)

Tạo lúc 2026-12-06 12:27 từ các báo cáo trong `ket_qua/Qwen2.5-3B-Instruct_run04/`. Public Validation (n = 2.257); mã băm danh sách: `02c697070895f1e0`.

## Bảng 1. QWK trên Public Validation

| he | loai | qwk | do_lech_seed | ci95_thap | ci95_cao | so_lan_chay |
|---|---|---|---|---|---|---|
| T1b | Qwen2.5-3B + LoRA, điểm rồi nhãn | 0.7673 | 0.0025 | 0.7473 | 0.7826 | 3 |
| T0 | Qwen2.5-3B + LoRA, chỉ điểm | 0.7670 | 0.0029 | 0.7465 | 0.7819 | 3 |
| B0b | mốc cổ điển (Ridge) | 0.7609 |  | 0.7433 | 0.7785 | 1 |
| DeBERTa_all_scored | mô hình mã hóa (hồi quy) | 0.7589 |  | 0.7398 | 0.7771 | 1 |
| T1 | Qwen2.5-3B + LoRA, nhãn rồi điểm | 0.7557 | 0.0021 | 0.7351 | 0.7718 | 3 |
| B0a | mốc cổ điển (Ridge) | 0.7322 |  | 0.7112 | 0.7527 | 1 |

## Bảng 2. QWK theo đề

| de | T0 | T1 | T1b | B0a | B0b | DeBERTa_all_scored | n_bai |
|---|---|---|---|---|---|---|---|
| "A Cowboy Who Rode the Waves" | 0.5983 | 0.5831 | 0.5823 | 0.4433 | 0.5750 | 0.6538 | 164.0000 |
| Driverless cars | 0.7362 | 0.7093 | 0.7271 | 0.7432 | 0.7492 | 0.7480 | 806.0000 |
| Exploring Venus | 0.7433 | 0.7332 | 0.7527 | 0.7157 | 0.7339 | 0.7310 | 447.0000 |
| Facial action coding system | 0.8060 | 0.7971 | 0.8064 | 0.7457 | 0.7772 | 0.7738 | 562.0000 |
| The Face on Mars | 0.6736 | 0.7014 | 0.6962 | 0.5888 | 0.6485 | 0.6411 | 278.0000 |
| macro_mean | 0.7115 | 0.7048 | 0.7129 | 0.6473 | 0.6968 | 0.7095 |  |

## Bảng 3. So sánh có cặp

| ho | so_sanh | chenh_qwk | ci95_thap | ci95_cao | p_holm | co_y_nghia_holm_0.05 |
|---|---|---|---|---|---|---|
| Public Validation, 3 seed (nb07) | T1-T0 (TB 3 seed) | -0.0117 | -0.0206 | -0.0031 | 0.0600 | False |
| Public Validation, 3 seed (nb07) | T1b-T0 (TB 3 seed) | 0.0002 | -0.0069 | 0.0075 | 1.0000 | False |
| Public Validation, 3 seed (nb07) | T1-T1b (TB 3 seed) | -0.0119 | -0.0184 | -0.0050 | 0.0000 | True |
| Public Validation, 3 seed (nb07) | T1 - B0b (TB 3 seed) | -0.0050 | -0.0197 | 0.0112 | 1.0000 | False |
| Public Validation, 3 seed (nb07) | T0 - B0b (TB 3 seed) | 0.0067 | -0.0071 | 0.0207 | 1.0000 | False |
| Public Validation, 3 seed (nb07) | T1b - B0b (TB 3 seed) | 0.0069 | -0.0075 | 0.0224 | 1.0000 | False |
| Public Validation, seed 42 (nb10) | DeBERTa_all_scored - T0 | -0.0056 | -0.0193 | 0.0072 | 0.8760 | False |
| Public Validation, seed 42 (nb10) | DeBERTa_all_scored - T1b | -0.0077 | -0.0231 | 0.0054 | 0.8760 | False |
| Public Validation, seed 42 (nb10) | DeBERTa_all_scored - B0b | -0.0020 | -0.0161 | 0.0123 | 0.8760 | False |
| Private Test, mỗi seed trung bình (nb11) | T1 - T0 | -0.0131 | -0.0189 | -0.0075 | 0.0000 | True |
| Private Test, mỗi seed trung bình (nb11) | T1b - T0 | 0.0041 | -0.0003 | 0.0083 | 0.1360 | False |
| Private Test, mỗi seed trung bình (nb11) | T1b - T1 | 0.0172 | 0.0126 | 0.0216 | 0.0000 | True |
| Private Test, mỗi seed trung bình (nb11) | T2_grpo_quad - T1b | 0.0008 | -0.0022 | 0.0035 | 0.5680 | False |
| Private Test, mỗi seed trung bình (nb11) | T2_grpo_quad - T1b_cont | 0.0166 | 0.0105 | 0.0222 | 0.0000 | True |

## Bảng 4. Công bằng (tóm tắt)

| thuoc_tinh | he | so_nhom | khoang_cach_qwk | nhom_qwk_thap | smd_lon_nhat | nhom_smd_lon_nhat |
|---|---|---|---|---|---|---|
| ell_status | T0 | 2 | 0.0138 | Yes | -0.0849 | Yes |
| ell_status | T1 | 2 | 0.0025 | Yes | -0.1161 | Yes |
| ell_status | T1b | 2 | 0.0131 | Yes | -0.1110 | Yes |
| ell_status | B0a | 2 | 0.0451 | Yes | 0.1671 | Yes |
| ell_status | B0b | 2 | 0.0125 | Yes | 0.0480 | No |
| economically_disadvantaged | T0 | 2 | 0.0034 | Economically disadvantaged | 0.0147 | Not economically disadvantaged |
| economically_disadvantaged | T1 | 2 | 0.0149 | Economically disadvantaged | -0.0574 | Economically disadvantaged |
| economically_disadvantaged | T1b | 2 | 0.0125 | Economically disadvantaged | -0.0369 | Economically disadvantaged |
| economically_disadvantaged | B0a | 2 | 0.0105 | Economically disadvantaged | 0.0606 | Economically disadvantaged |
| economically_disadvantaged | B0b | 2 | 0.0031 | Economically disadvantaged | 0.0443 | Economically disadvantaged |
| student_disability_status | T0 | 2 | 0.0813 | Identified as having disability | -0.0385 | Identified as having disability |
| student_disability_status | T1 | 2 | 0.0900 | Identified as having disability | -0.1041 | Identified as having disability |
| student_disability_status | T1b | 2 | 0.0665 | Identified as having disability | -0.0881 | Identified as having disability |
| student_disability_status | B0a | 2 | 0.0853 | Identified as having disability | 0.1013 | Identified as having disability |
| student_disability_status | B0b | 2 | 0.0681 | Identified as having disability | 0.0493 | Not identified as having disability |
| gender | T0 | 2 | 0.0030 | F | 0.0150 | F |
| gender | T1 | 2 | 0.0077 | M | -0.0589 | M |
| gender | T1b | 2 | 0.0055 | M | -0.0334 | M |
| gender | B0a | 2 | 0.0048 | F | 0.0535 | F |
| gender | B0b | 2 | 0.0078 | F | 0.0543 | F |
| race_ethnicity | T0 | 5 | 0.1723 | Two or more races/Other | -0.0331 | Two or more races/Other |
| race_ethnicity | T1 | 5 | 0.1770 | Two or more races/Other | -0.0810 | Two or more races/Other |
| race_ethnicity | T1b | 5 | 0.1749 | Two or more races/Other | -0.0673 | Asian/Pacific Islander |
| race_ethnicity | B0a | 5 | 0.1878 | Two or more races/Other | 0.0904 | Black/African American |
| race_ethnicity | B0b | 5 | 0.1401 | Two or more races/Other | 0.0921 | Black/African American |
| grade_level | T0 | 3 | 0.1781 | 6 | -0.4248 | 6 |
| grade_level | T1 | 3 | 0.1774 | 6 | -0.4134 | 6 |
| grade_level | T1b | 3 | 0.1932 | 6 | -0.4319 | 6 |
| grade_level | B0a | 3 | 0.3109 | 6 | 0.3087 | 8 |
| grade_level | B0b | 3 | 0.1969 | 6 | 0.2532 | 8 |

## Bảng 5. Private Test
| he | qwk_trung_binh | do_lech_seed | n_seed | n_hop_le_toi_thieu |
|---|---|---|---|---|
| T2_grpo_quad | 0.7909 | 0.0059 | 3 | 5157 |
| T1b | 0.7901 | 0.0013 | 3 | 5156 |
| T0 | 0.7861 | 0.0024 | 3 | 5159 |
| T1b_cont | 0.7810 |  | 1 | 5159 |
| T1 | 0.7729 | 0.0021 | 3 | 5157 |

## Giới hạn
* mô hình 3B lượng tử 4-bit
* 3 seed: độ lệch chuẩn giữa seed chỉ là ước lượng thô
* B0a/B0b là bản tự cài đặt, chưa đối chiếu với mã của Vinh
* Public Validation, chưa phải Private Test
* khoảng tin cậy bootstrap chỉ phản ánh việc chọn bài
* B0a/B0b là bản tự cài đặt, chưa đối chiếu với mã của Vinh.
* Phân tích công bằng là mô tả, không kết luận nhân quả; nhóm khối lớp lẫn với đề.

