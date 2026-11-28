# 05 — Đặc tả Rubric Chính thức & Đề bài (ASAP 2.0)

> **Trạng thái Tài liệu**: Đặc tả Chuẩn gốc Đã xác minh + Phân tách Phương pháp Đề xuất  
> **Cập nhật lần cuối**: 2026-11-28  
> **Tài liệu Nguồn**: `data/ASAP_2.0-main/asap_scoring_rubric.docx`, `ASAP_2_Final_github_train.csv`, `ASAP_2_Final_github_test.csv`, `ASAP2_source-texts/*.pdf`  
> **Tài liệu Liên quan**: [02_DATASET_AUDIT.md](02_DATASET_AUDIT.md) | [06_RESEARCH_PROTOCOL.md](06_RESEARCH_PROTOCOL.md) | [07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md) | [ADR-002](decisions/ADR-002-image-pdf-source-text-ocr-strategy.md) | [ADR-004](decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md)

---

> [!IMPORTANT]
> **Ranh giới Tuyệt đối giữa Chuẩn gốc Chính thức và Phương pháp Đề xuất**  
> **Phần A** tái hiện nguyên văn nội dung đã xác minh trích xuất trực tiếp từ `data/ASAP_2.0-main/asap_scoring_rubric.docx` và các file CSV của bộ dữ liệu, kèm bản dịch tiếng Việt tham khảo. TUYỆT ĐỐI KHÔNG chỉnh sửa câu chữ nguyên bản tiếng Anh hoặc tự ý thêm/bớt tiêu chí chấm điểm.  
> **Phần B** định nghĩa cách phân rã khía cạnh phân tích và schema Argument Mining **ĐỀ XUẤT (`PROPOSED`)** dùng cho các điều kiện thực nghiệm `E4`–`E5`.

---

## Phần A: Rubric & Đề bài Chính thức của ASAP 2.0 (`VERIFIED`)

### A.1 Biểu mẫu Chấm điểm Tổng thể Chính thức (`Holistic Rating Form` — `asap_scoring_rubric.docx`)

Việc trích xuất XML trực tiếp từ `word/document.xml` trong `data/ASAP_2.0-main/asap_scoring_rubric.docx` xác nhận các sự kiện sau:

1. **Tiêu đề**: `Holistic Rating Form`
2. **Thang điểm**: Số nguyên từ `1` (thấp nhất) đến `6` (cao nhất), kèm quy ước khoảng cách bằng nhau giữa các bậc điểm.
3. **Tài liệu đi kèm bị thiếu**: Đoạn mở đầu nhắc tới *"completing the analytical rating form"* và *"As with the analytical rating form..."*, tuy nhiên **không có biểu mẫu chấm điểm phân tích (analytical rating form) nào tồn tại** trong `data/ASAP_2.0-main/`. Chỉ có `Holistic Rating Form`.
4. **Lỗi định dạng/chính tả trong file DOCX gốc**: Tài liệu `.docx` gốc chứa một số lỗi ngữ pháp/dấu câu nhỏ (như `"generally using"`, `"exhibits adequate;"`, `"displays;"`) và tách `SCORE OF 1` thành hai đoạn XML (`[P14]` và `[P15]`). Toàn bộ được giữ nguyên văn ở phần **Nguyên bản tiếng Anh** bên dưới để bảo đảm độ trung thực cho prompt và kiểm toán.

#### A.1.1 Nguyên bản tiếng Anh (Official Verbatim — Bất biến)

> **Holistic Rating Form**
>
> After reading each essay and completing the analytical rating form, assign a holistic score based on the rubric below. For the following evaluations you will need to use a grading scale between 1 (minimum) and 6 (maximum). As with the analytical rating form, the distance between each grade (e.g., 1-2, 3-4, 4-5) should be considered equal.
>
> **SCORE OF 6:** An essay in this category demonstrates clear and consistent mastery, although it may have a few minor errors. A typical essay effectively and insightfully develops a point of view on the issue and demonstrates outstanding critical thinking; the essay uses clearly appropriate examples, reasons, and other evidence taken from the source text(s) to support its position; the essay is well organized and clearly focused, demonstrating clear coherence and smooth progression of ideas; the essay exhibits skillful use of language, using a varied, accurate, and apt vocabulary and demonstrates meaningful variety in sentence structure; the essay is free of most errors in grammar, usage, and mechanics.
>
> **SCORE OF 5:** An essay in this category demonstrates reasonably consistent mastery, although it will have occasional errors or lapses in quality. A typical essay effectively develops a point of view on the issue and demonstrates strong critical thinking; the essay generally using appropriate examples, reasons, and other evidence taken from the source text(s) to support its position; the essay is well organized and focused, demonstrating coherence and progression of ideas; the essay exhibits facility in the use of language, using appropriate vocabulary demonstrates variety in sentence structure; the essay is generally free of most errors in grammar, usage, and mechanics.
>
> **SCORE OF 4:** An essay in this category demonstrates adequate mastery, although it will have lapses in quality. A typical essay develops a point of view on the issue and demonstrates competent critical thinking; the essay using adequate examples, reasons, and other evidence taken from the source text(s) to support its position; the essay is generally organized and focused, demonstrating some coherence and progression of ideas exhibits adequate; the essay may demonstrate inconsistent facility in the use of language, using generally appropriate vocabulary demonstrates some variety in sentence structure; the essay may have some errors in grammar, usage, and mechanics.
>
> **SCORE OF 3:** An essay in this category demonstrates developing mastery, and is marked by ONE OR MORE of the following weaknesses: develops a point of view on the issue, demonstrating some critical thinking, but may do so inconsistently or use inadequate examples, reasons, or other evidence taken from the source texts to support its position; the essay is limited in its organization or focus, or may demonstrate some lapses in coherence or progression of ideas displays; the essay may demonstrate facility in the use of language, but sometimes uses weak vocabulary or inappropriate word choice and/or lacks variety or demonstrates problems in sentence structure; the essay may contain an accumulation of errors in grammar, usage, and mechanics.
>
> **SCORE OF 2:** An essay in this category demonstrates little mastery, and is flawed by ONE OR MORE of the following weaknesses: develops a point of view on the issue that is vague or seriously limited, and demonstrates weak critical thinking; the essay provides inappropriate or insufficient examples, reasons, or other evidence taken from the source text to support its position; the essay is poorly organized and/or focused, or demonstrates serious problems with coherence or progression of ideas; the essay displays very little facility in the use of language, using very limited vocabulary or incorrect word choice and/or demonstrates frequent problems in sentence structure; the essay contains errors in grammar, usage, and mechanics so serious that meaning is somewhat obscured.
>
> **SCORE OF 1:** An essay in this category demonstrates very little or no mastery, and is severely flawed by ONE OR MORE of the following weaknesses: develops no viable point of view on the issue, or provides little or no evidence to support its position; the essay is disorganized or unfocused, resulting in a disjointed or incoherent essay; the essay displays fundamental errors in vocabulary and/or demonstrates severe flaws in sentence structure; the essay contains pervasive errors in grammar, usage, or mechanics that persistently interfere with meaning.

#### A.1.2 Bản dịch Tiếng Việt Tham khảo (Không thay thế Nguyên bản Tiếng Anh trong Prompt)

> **Biểu mẫu Chấm điểm Tổng thể (`Holistic Rating Form`)**
>
> Sau khi đọc từng bài luận và hoàn thành biểu mẫu chấm điểm phân tích, hãy gán một điểm tổng thể dựa trên rubric dưới đây. Đối với các đánh giá sau, bạn cần sử dụng thang điểm từ 1 (tối thiểu) đến 6 (tối đa). Tương tự như biểu mẫu chấm điểm phân tích, khoảng cách giữa mỗi bậc điểm (ví dụ: 1-2, 3-4, 4-5) phải được coi là bằng nhau.
>
> **ĐIỂM 6 (`SCORE OF 6`):** Bài luận ở mức này thể hiện sự làm chủ rõ ràng và nhất quán, mặc dù có thể còn một vài lỗi nhỏ. Một bài luận điển hình phát triển quan điểm về vấn đề một cách hiệu quả và sâu sắc, thể hiện tư duy phản biện xuất sắc; bài luận sử dụng các ví dụ, lý lẽ và bằng chứng khác hoàn toàn phù hợp được lấy từ (các) văn bản nguồn để bảo vệ lập trường của mình; bài luận được tổ chức tốt và tập trung rõ ràng, thể hiện tính mạch lạc rõ nét và sự phát triển ý tưởng trôi chảy; bài luận thể hiện khả năng sử dụng ngôn ngữ điêu luyện, dùng vốn từ vựng đa dạng, chính xác và đắt giá, đồng thời thể hiện sự đa dạng có chủ đích trong cấu trúc câu; bài luận hầu như không mắc lỗi về ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu (mechanics).
>
> **ĐIỂM 5 (`SCORE OF 5`):** Bài luận ở mức này thể hiện sự làm chủ tương đối nhất quán, mặc dù thỉnh thoảng có lỗi hoặc sụt giảm chất lượng. Một bài luận điển hình phát triển quan điểm về vấn đề một cách hiệu quả và thể hiện tư duy phản biện vững vàng; bài luận nhìn chung sử dụng các ví dụ, lý lẽ và bằng chứng khác phù hợp được lấy từ (các) văn bản nguồn để bảo vệ lập trường của mình; bài luận được tổ chức tốt và tập trung, thể hiện tính mạch lạc và sự phát triển ý tưởng; bài luận thể hiện sự thành thạo trong sử dụng ngôn ngữ, dùng từ vựng phù hợp và thể hiện sự đa dạng trong cấu trúc câu; bài luận nhìn chung hầu như không mắc lỗi về ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu.
>
> **ĐIỂM 4 (`SCORE OF 4`):** Bài luận ở mức này thể hiện sự làm chủ ở mức đạt yêu cầu, mặc dù vẫn có những điểm sụt giảm chất lượng. Một bài luận điển hình phát triển quan điểm về vấn đề và thể hiện tư duy phản biện đủ năng lực; bài luận sử dụng các ví dụ, lý lẽ và bằng chứng khác ở mức đạt yêu cầu được lấy từ (các) văn bản nguồn để bảo vệ lập trường của mình; bài luận nhìn chung có tổ chức và tập trung, thể hiện ở mức đạt yêu cầu một số tính mạch lạc và tiến triển ý tưởng; bài luận có thể thể hiện khả năng sử dụng ngôn ngữ chưa thật ổn định, dùng từ vựng nhìn chung phù hợp và có một phần đa dạng trong cấu trúc câu; bài luận có thể mắc một số lỗi về ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu.
>
> **ĐIỂM 3 (`SCORE OF 3`):** Bài luận ở mức này thể hiện sự làm chủ đang hình thành, và bị đánh dấu bởi MỘT HOẶC NHIỀU điểm yếu sau: phát triển một quan điểm về vấn đề và thể hiện một phần tư duy phản biện, nhưng có thể làm điều đó thiếu nhất quán hoặc sử dụng các ví dụ, lý lẽ hay bằng chứng khác từ các văn bản nguồn chưa thỏa đáng để bảo vệ lập trường; bài luận bị hạn chế về tổ chức hoặc trọng tâm, hoặc bộc lộ một số đứt gãy về tính mạch lạc hay tiến triển ý tưởng; bài luận có thể thể hiện khả năng sử dụng ngôn ngữ ở mức độ nhất định, nhưng đôi khi dùng từ vựng yếu hoặc lựa chọn từ chưa phù hợp và/hoặc thiếu đa dạng hay gặp vấn đề về cấu trúc câu; bài luận có thể chứa sự tích tụ của nhiều lỗi về ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu.
>
> **ĐIỂM 2 (`SCORE OF 2`):** Bài luận ở mức này thể hiện rất ít sự làm chủ, và mắc lỗi ở MỘT HOẶC NHIỀU điểm yếu sau: phát triển một quan điểm về vấn đề mơ hồ hoặc bị hạn chế nghiêm trọng, và thể hiện tư duy phản biện yếu; bài luận cung cấp các ví dụ, lý lẽ hoặc bằng chứng khác từ văn bản nguồn không phù hợp hoặc không đủ để bảo vệ lập trường; bài luận được tổ chức kém và/hoặc thiếu tập trung, hoặc thể hiện vấn đề nghiêm trọng về tính mạch lạc hay tiến triển ý tưởng; bài luận cho thấy rất ít khả năng sử dụng ngôn ngữ, dùng vốn từ vựng rất hạn chế hoặc chọn từ sai và/hoặc thường xuyên gặp vấn đề về cấu trúc câu; bài luận chứa các lỗi về ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu nghiêm trọng đến mức làm ý nghĩa bị che mờ phần nào.
>
> **ĐIỂM 1 (`SCORE OF 1`):** Bài luận ở mức này thể hiện rất ít hoặc hầu như không có sự làm chủ, và bị khiếm khuyết nghiêm trọng bởi MỘT HOẶC NHIỀU điểm yếu sau: không phát triển được quan điểm khả thi nào về vấn đề, hoặc cung cấp rất ít hay không có bằng chứng bảo vệ lập trường; bài luận mất tổ chức hoặc lạc trọng tâm, dẫn đến một bài viết rời rạc hoặc thiếu mạch lạc; bài luận bộc lộ các lỗi cơ bản về từ vựng và/hoặc cho thấy sai sót nghiêm trọng trong cấu trúc câu; bài luận chứa dày đặc lỗi về ngữ pháp, cách dùng từ hoặc quy chuẩn chính tả/dấu câu gây cản trở liên tục tới khả năng hiểu nghĩa.

---

### A.2 Năm Khía cạnh Lặp lại Chính thức của Rubric (Suy trực tiếp từ A.1)

Mỗi bậc điểm (`6` xuống `1`) đều đánh giá năm mệnh đề phân tách bởi dấu chấm phẩy (riêng ở Điểm `1`, mệnh đề 1 và 2 được gộp thành *"develops no viable point of view on the issue, or provides little or no evidence to support its position"*):

| STT | Khía cạnh Rubric Chính thức | Mô tả Neo ở Điểm `6` | Mô tả Neo ở Điểm `3` | Mô tả Neo ở Điểm `1` |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Quan điểm & Tư duy Phản biện** (`Point of View & Critical Thinking`) | Phát triển quan điểm hiệu quả & sâu sắc; tư duy phản biện xuất sắc | Có phát triển quan điểm, có phần tư duy phản biện nhưng thiếu nhất quán | Không phát triển được quan điểm khả thi về vấn đề |
| **2** | **Bằng chứng & Lý lẽ từ Văn bản Nguồn** (`Source-Text Evidence & Reasons`) | Ví dụ, lý lẽ, bằng chứng lấy từ (các) văn bản nguồn hoàn toàn phù hợp | Ví dụ, lý lẽ hoặc bằng chứng từ các văn bản nguồn chưa thỏa đáng | Cung cấp rất ít hoặc không có bằng chứng bảo vệ lập trường |
| **3** | **Tổ chức, Trọng tâm & Mạch lạc** (`Organization, Focus & Coherence`) | Tổ chức tốt, tập trung rõ ràng, mạch lạc rõ nét & ý tưởng trôi chảy | Hạn chế về tổ chức/trọng tâm; có đứt gãy về mạch lạc hoặc tiến triển ý | Mất tổ chức hoặc lạc trọng tâm; bài viết rời rạc hoặc thiếu mạch lạc |
| **4** | **Năng lực Ngôn ngữ: Từ vựng & Đa dạng Câu** (`Language Facility`) | Sử dụng ngôn ngữ điêu luyện; từ vựng đa dạng, chính xác, đắt giá; đa dạng câu có chủ đích | Từ vựng yếu/chọn từ chưa phù hợp và/hoặc thiếu đa dạng hay lỗi cấu trúc câu | Lỗi từ vựng cơ bản và/hoặc sai sót nghiêm trọng về cấu trúc câu |
| **5** | **Ngữ pháp, Cách dùng từ & Quy chuẩn Viết** (`Grammar, Usage & Mechanics`) | Hầu như không mắc lỗi ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu | Có thể tích tụ nhiều lỗi ngữ pháp, cách dùng từ và quy chuẩn chính tả/dấu câu | Lỗi dày đặc gây cản trở liên tục tới khả năng hiểu nghĩa |

> **Lưu ý Logic Chấm điểm**: Điểm `6`–`4` đại diện cho các mức làm chủ tích cực trên tất cả các mệnh đề (*"demonstrates ... mastery, although..."*), trong khi Điểm `3`–`1` được kích hoạt khi xuất hiện điểm yếu (*"marked/flawed by ONE OR MORE of the following weaknesses"*).

---

### A.3 Danh sách Đề bài Chính thức & Ánh xạ Văn bản Nguồn (`VERIFIED`)

Toàn bộ `24,728` bài luận đều có `task = "Text dependent"`. Mỗi `prompt_name` ánh xạ 1-1 tới một `grade_level` duy nhất và một chuỗi `assignment` chuẩn duy nhất (ngoại trừ `28` dòng bị thiếu metadata nơi `assignment == "NA"`):

#### Bảng Ánh xạ & Nguyên bản `assignment` Tiếng Anh

| `prompt_name` | Khối | Phân bố (`Train / Test`) | File PDF Nguồn | Khả năng Trích xuất PDF | Nguyên bản `assignment` Tiếng Anh (Official Verbatim) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `"A Cowboy Who Rode the Waves"` | `6` | `1,648` / `527` | `IN5_a_cowboy_who_rode_the_waves.pdf` (1 trang) | **Chỉ chứa ảnh** (1 token chữ) | `You have just read the article, 'A Cowboy Who Rode the Waves.' Luke's participation in the Seagoing Cowboys program allowed him to experience adventures and visit many unique places. Using information from the article, write an argument from Luke's point of view convincing others to participate in the Seagoing Cowboys program. Be sure to include: reasons to join the program; details from the article to support Luke's claims; an introduction, a body, and a conclusion to your essay.` |
| `The Face on Mars` | `8` | `2,094` / `921` | `IN6_the_face_on_mars.pdf` (1 trang) | **Chỉ chứa ảnh** (1 token chữ) | `You have read the article 'Unmasking the Face on Mars.' Imagine you are a scientist at NASA discussing the Face with someone who thinks it was created by aliens. Using information in the article, write an argumentative essay to convince someone that the Face is just a natural landform.Be sure to include: claims to support your argument that the Face is a natural landform; evidence from the article to support your claims; an introduction, a body, and a conclusion to your argumentative essay.` |
| `Driverless cars` | `10` | `3,500` / `2,670` | `IN2_driverless_cars.pdf` (4 trang) | **Chỉ chứa ảnh** (13 token chữ) | `In the article “Driverless Cars are Coming,” the author presents both positive and negative aspects of driverless cars. Using details from the article, create an argument for or against the development of these cars.  Be sure to include: your position on driverless cars; appropriate details from the article that support your position; an introduction, a body, and a conclusion to your argumentative essay.` |
| `Exploring Venus` | `10` | `3,017` / `1,463` | `IN3_exploring_venus.pdf` (4 trang) | **Chỉ chứa ảnh** (13 token chữ) | `In "The Challenge of Exploring Venus," the author suggests studying Venus is a worthy pursuit despite the dangers it presents. Using details from the article, write an essay evaluating how well the author supports this idea. Be sure to include: a claim that evaluates how well the author supports the idea that studying Venus is a worthy pursuit despite the dangers; an explanation of the evidence from the article that supports your claim; an introduction, a body, and a conclusion to your essay.` |
| `Facial action coding system` | `10` | `3,043` / `1,840` | `IN1_facial_action_coding_system.pdf` (4 trang) | **Chỉ chứa ảnh** (13 token chữ) | `In the article "Making Mona Lisa Smile," the author describes how a new technology called the Facial Action Coding System enables computers to identify human emotions. Using details from the article, write an essay arguing whether the use of this technology to read the emotional expressions of students in a classroom is valuable.` |
| `Does the electoral college work?` | `9` | `2,046` / `0` (**Chỉ Train**) | `FL1_does_the_electoral_college_work.pdf` (7 trang) | **Tìm kiếm văn bản được** (`2,399` từ, 3 nguồn) | `Write a letter to your state senator in which you argue in favor of keeping the Electoral College or changing to election by popular vote for the president of the United States. Use the information from the texts in your essay. Manage your time carefully so that you can read the passages; plan your response; write your response; and revise and edit your response. Be sure to include a claim; address counterclaims; use evidence from multiple sources; and avoid overly relying on one source. Your response should be in the form of a multiparagraph essay. Write your essay in the space provided.` |
| `Car-free cities` | `10` | `1,959` / `0` (**Chỉ Train**) | `FL2_car-free_cities.pdf` (8 trang) | **Tìm kiếm văn bản được** (`2,314` từ, 4 nguồn) | `Write an explanatory essay to inform fellow citizens about the advantages of limiting car usage. Your essay must be based on ideas and information that can be found in the passage set. Manage your time carefully so that you can read the passages; plan your response; write your response; and revise and edit your response. Be sure to use evidence from multiple sources; and avoid overly relying on one source. Your response should be in the form of a multiparagraph essay. Write your essay in the space provided.` |

#### Bản dịch Tiếng Việt Tham khảo của 7 Đề bài (`assignment`)

1. **`"A Cowboy Who Rode the Waves"`**: Bạn vừa đọc bài báo `'A Cowboy Who Rode the Waves.'` Việc Luke tham gia chương trình Seagoing Cowboys đã cho phép cậu trải nghiệm nhiều cuộc phiêu lưu và thăm nhiều địa điểm độc đáo. Sử dụng thông tin từ bài báo, hãy viết một bài luận nghị luận theo góc nhìn của Luke để thuyết phục người khác tham gia chương trình Seagoing Cowboys. Hãy chắc chắn bao gồm: các lý do để tham gia chương trình; các chi tiết từ bài báo để hỗ trợ luận điểm của Luke; phần mở bài, thân bài và kết bài cho bài luận của bạn.
2. **`The Face on Mars`**: Bạn đã đọc bài báo `'Unmasking the Face on Mars.'` Hãy tưởng tượng bạn là một nhà khoa học tại NASA đang thảo luận về "Khuôn mặt" (Face) với một người tin rằng nó do người ngoài hành tinh tạo ra. Sử dụng thông tin trong bài báo, hãy viết một bài luận nghị luận để thuyết phục người đó rằng Khuôn mặt chỉ là một dạng địa hình tự nhiên. Hãy chắc chắn bao gồm: các luận điểm để bảo vệ lập luận rằng Khuôn mặt là một dạng địa hình tự nhiên; bằng chứng từ bài báo để hỗ trợ luận điểm của bạn; phần mở bài, thân bài và kết bài cho bài luận nghị luận của bạn.
3. **`Driverless cars`**: Trong bài báo `“Driverless Cars are Coming,”` tác giả trình bày cả khía cạnh tích cực lẫn tiêu cực của xe tự lái. Sử dụng các chi tiết từ bài báo, hãy xây dựng một lập luận ủng hộ hoặc phản đối việc phát triển loại xe này. Hãy chắc chắn bao gồm: lập trường của bạn về xe tự lái; các chi tiết phù hợp từ bài báo để hỗ trợ lập trường của bạn; phần mở bài, thân bài và kết bài cho bài luận nghị luận của bạn.
4. **`Exploring Venus`**: Trong `"The Challenge of Exploring Venus,"` tác giả gợi ý rằng việc nghiên cứu Sao Kim là một nỗ lực xứng đáng bất chấp những nguy hiểm mà nó mang lại. Sử dụng các chi tiết từ bài báo, hãy viết một bài luận đánh giá mức độ thuyết phục mà tác giả hỗ trợ cho ý tưởng này. Hãy chắc chắn bao gồm: một luận điểm đánh giá mức độ tác giả bảo vệ ý tưởng rằng nghiên cứu Sao Kim là nỗ lực xứng đáng bất chấp hiểm nguy; phần giải thích các bằng chứng từ bài báo hỗ trợ cho luận điểm của bạn; phần mở bài, thân bài và kết bài cho bài luận của bạn.
5. **`Facial action coding system`**: Trong bài báo `"Making Mona Lisa Smile,"` tác giả mô tả cách một công nghệ mới mang tên Facial Action Coding System cho phép máy tính nhận diện cảm xúc con người. Sử dụng các chi tiết từ bài báo, hãy viết một bài luận tranh luận xem việc sử dụng công nghệ này để đọc biểu cảm cảm xúc của học sinh trong lớp học có giá trị hay không.
6. **`Does the electoral college work?`**: Hãy viết một bức thư gửi thượng nghị sĩ bang của bạn, trong đó bạn lập luận ủng hộ việc giữ lại Đại cử tri đoàn (Electoral College) hoặc chuyển sang bầu cử tổng thống Hoa Kỳ bằng phổ thông đầu phiếu. Sử dụng thông tin từ các văn bản trong bài luận của bạn. Quản lý thời gian cẩn thận để có thể đọc các đoạn văn; lập dàn ý câu trả lời; viết câu trả lời; và rà soát, chỉnh sửa câu trả lời. Hãy chắc chắn bao gồm một luận điểm (claim); giải quyết các luận điểm phản biện (counterclaims); sử dụng bằng chứng từ nhiều nguồn; và tránh phụ thuộc quá mức vào một nguồn duy nhất. Câu trả lời của bạn phải ở dạng bài luận nhiều đoạn văn. Viết bài luận vào khoảng trống được cung cấp.
7. **`Car-free cities`**: Hãy viết một bài luận giải thích để thông tin tới các công dân đồng hương về những lợi ích của việc hạn chế sử dụng ô tô. Bài luận của bạn phải dựa trên các ý tưởng và thông tin có thể tìm thấy trong tập đoạn văn bản. Quản lý thời gian cẩn thận để có thể đọc các đoạn văn; lập dàn ý câu trả lời; viết câu trả lời; và rà soát, chỉnh sửa câu trả lời. Hãy chắc chắn sử dụng bằng chứng từ nhiều nguồn; và tránh phụ thuộc quá mức vào một nguồn duy nhất. Câu trả lời của bạn phải ở dạng bài luận nhiều đoạn văn. Viết bài luận vào khoảng trống được cung cấp.

---

## Phần B: Các Mở rộng Phương pháp Đề xuất (`PROPOSED` — Không phải Dữ liệu Chính thức ASAP 2.0)

### B.1 Structured Analytic Evaluation Theo 5 Khía cạnh Chính thức (`E4` & `E5`)

- **Mâu thuẫn đã xác định trước đây**: Bản `TASKS.md` ban đầu (dòng 32) đề xuất 4 khía cạnh cho `analytic_feedback` (gộp Năng lực Ngôn ngữ và Ngữ pháp/Cách dùng từ/Chính tả), trong khi `asap_scoring_rubric.docx` chính thức định nghĩa **5 mệnh đề lặp lại tách biệt**.
- **Quyết định đồng bộ ([ADR-004](decisions/ADR-004-experimental-design-e1-to-e5-ablation-ladder.md))**: Ánh xạ `analytic_feedback` theo tỷ lệ 1-1 với **5 khía cạnh chính thức của rubric** (`Structured Analytic Evaluation`, không yêu cầu model tiết lộ hidden Chain-of-Thought):
  1. `point_of_view_and_critical_thinking` (Quan điểm & Tư duy phản biện)
  2. `source_evidence_and_reasoning` (Bằng chứng nguồn & Lý lẽ)
  3. `organization_and_coherence` (Tổ chức & Tính mạch lạc)
  4. `language_facility_and_style` (Năng lực ngôn ngữ & Phong cách diễn đạt)
  5. `grammar_usage_and_mechanics` (Ngữ pháp, Cách dùng từ & Quy chuẩn viết)
- Mỗi khía cạnh chỉ nhận một phân tích/nhận xét định tính có cấu trúc bằng văn bản (`PROPOSED` — **TUYỆT ĐỐI KHÔNG tự tạo điểm số thành phần (`numeric subscores` `1`–`6`) khi không có nhãn ground-truth tương ứng trong ASAP 2.0**). Điểm `holistic_score` (`1`–`6` số nguyên) là đầu ra điểm số duy nhất để đối chiếu với `score` gốc.

### B.2 Schema Khai phá Cấu trúc Lập luận Đề xuất (`E5` Only — Structured Argument Mining)

Để hiện thực hóa việc kiểm chứng lập luận bám nguồn mà không bịa đặt nhãn vàng, `E5` bổ sung trích xuất `argument_analysis` tường minh theo 4 nhóm **`Claim`**, **`Evidence`**, **`Reasoning`**, **`Counterargument`** **trước khi** thực hiện `Structured Analytic Evaluation`:

| Thành phần (`Claim / Evidence / Reasoning / Counterargument`) | Định nghĩa Đề xuất | Yêu cầu Bám gốc (Grounding) |
| :--- | :--- | :--- |
| **`Claim`**: `central_claim` | Luận điểm/lập trường chính của người viết trả lời đề bài (`assignment`). | Tóm tắt + tùy chọn đoạn trích nguyên văn từ bài luận. |
| **`Claim`**: `supporting_claims` | Các luận điểm phụ tách biệt được nêu để bảo vệ hoặc đánh giá lập trường chính. | Chỉ phản ánh văn bản học sinh viết; không tự suy diễn/bịa luận điểm. |
| **`Evidence`**: `source_evidence` | Các sự kiện, ví dụ hoặc diễn giải cụ thể được trích dẫn từ (các) văn bản nguồn đã xác minh. | Phân loại thành `accurate_and_attributed`, `accurate_unattributed`, `paraphrased_distorted`, `unsupported_or_fabricated`, hoặc `pure_copy_without_synthesis`, kèm ID/đoạn trích nguồn khớp nếu có. |
| **`Reasoning`**: `reasoning_links` | Phần giải thích tường minh kết nối bằng chứng đã trích dẫn ngược về luận điểm (lập luận giải thích / warrant). | Đánh giá xem có lập luận giải thích thực sự hay chỉ thả trích dẫn rời rạc. |
| **`Counterargument`**: `counterclaims_and_rebuttal` | Sự ghi nhận và/hoặc bác bỏ các quan điểm đối lập (đặc biệt quan trọng cho `FL1` và các đề bài mang tính đánh giá hai chiều như `Driverless cars`, `Facial action coding system`, `Exploring Venus`). | Ghi nhận là `present_addressed`, `mentioned_only`, hoặc `absent` (lưu ý: không phải mọi đề bài đều đòi hỏi phản biện như nhau, ví dụ `Car-free cities` là bài giải thích). |

> **Giới hạn Quan trọng**: ASAP 2.0 **KHÔNG** có bất kỳ chú thích đoạn lập luận nào của con người (`claims`, `evidence`, `reasoning`, `counterclaims`). Toàn bộ chỉ số `argument_analysis` được đánh giá thông qua kiểm tra đối chiếu/nhất quán tự động và tiểu mẫu kiểm toán bởi con người đề xuất ([docs/07_EXPERIMENTAL_PROTOCOL.md](07_EXPERIMENTAL_PROTOCOL.md)).
