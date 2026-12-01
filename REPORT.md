# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Dương Mạnh Hùng · **MSSV:** 2A202603431 · **Provider / model:** `LLM_PROVIDER=openai` (Groq OpenAI-compatible endpoint), `MODEL_STRONG=qwen/qwen3.8-27b` (và `allam-2-7b` cho phần còn lại khi chạm giới hạn 200K TPD của Groq free tier; `openai/gpt-oss-120b`/`20b` khi index), `MODEL_FAST=openai/gpt-oss-20b`.

---

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Trong `kb/llm.py`, mọi hệ thống đều đi qua cùng một hàm `chat()` và dùng chung `generate()` + `ANSWER_SYSTEM` trong `kb/flat_rag.py` (cùng client, cùng model, cùng prompt sinh câu trả lời). Chỉ có phần **ngữ cảnh (context)** đưa vào khác nhau, nên chênh lệch accuracy phản ánh chất lượng retrieval/cấu trúc tri thức chứ không phải mẹo prompt. Ngoài ra, cache lưu lại cả độ trễ (`sec`) ban đầu để chạy lại vẫn phản ánh latency thực.
   - `kb/llm.py` dùng `threading.local()` (`_local.usage`) để đếm token/latency riêng cho từng thread. Khi chạy song song bằng `imap()` / `pmap()`, mỗi worker reset bộ đếm cục bộ rồi cộng dồn (`_merge`) vào bộ đếm `Usage` của thread cha trong khối `with _lock:`. Trong `benchmark.py`, chi phí của LLM-as-judge được reset riêng sau khi đo xong hệ thống nên không tính lẫn vào chi phí của hệ thống.

2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Mỗi tệp trong `data/raw/*.md` có frontmatter gồm 7 trường: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (cộng `slug` từ tên tệp và `markdown` là phần thân).
   - `prev/next` và `links`: dùng trong **Part 3** (`tool_follow_links` của `agentic_rag.py` để agent đi theo liên kết sang trang kế tiếp) và **Part 5** (`deterministic_layer` của `graph_build.py` để tạo cạnh `NEXT` và `LINKS_TO`).
   - `symbols`: các API anchor mà trang liên kết tới (vd `Chart.load`), dùng trong **Part 5** (`deterministic_layer`) để tạo node `sym:*`, cạnh `MENTIONS` (Page → Symbol), cạnh `MEMBER_OF` (Symbol → Object), và gián tiếp tạo cạnh `RELATED` giữa các trang chia sẻ ≥ 2 thực thể ở lớp `derived`.

3. **Các loại câu hỏi trong `questions.json`; loại nào đoán flat RAG sẽ thua?**
   - 25 câu hỏi gồm 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán ban đầu: `flat` RAG sẽ yếu nhất ở **`conflict`** (`q11`: cần đồng thời các trang mâu thuẫn nhau), **`multi_hop`** (`q06`, `q17`, `q18`, `q23`), và **`cross_component`** (`q09`, `q10`, `q14`) vì thông tin nằm rải ở nhiều trang và chỉ truy hồi top-6 chunk một lần có thể bỏ sót nửa còn lại.

---

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng cộng** | **110** |

- **Trang ngắn nhất:** `examples-teammessages` (105 ký tự) · **Trang dài nhất:** `graph-nexus-timeline-js-api` (41.246 ký tự).
- **Số cặp gần trùng (Jaccard 5-shingle ≥ 0,5, khác section):** **16 cặp** (chủ yếu giữa `timeline-react-*` và `timeline-js-*`, vd `graph-nexus-timeline-react-accessibility` ↔ `graph-nexus-timeline-js-accessibility`).
- **Top symbol phổ biến nhất:** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` (6), `Chart.merge` (6), `Chart.options` (6), `Chart.setProperties` (6), `Graph.neighbours` (6).

**Nhận xét:** Corpus này gây khó cho chunk-level retrieval ở ba điểm: (1) **trùng lặp cao** giữa nhánh `timeline-js` và `timeline-react` (16 cặp gần giống hệt nhau) dễ chiếm hết slot top-k bằng cùng một nội dung; (2) **thông tin tương tác tính năng nằm rải nhiều trang** (vd `3D view` và `map mode`, `self links` và `graph-centrality`); và (3) **có mâu thuẫn ngầm giữa các trang** (vd trang `pdf-export` nói không có dependency nhưng `about-security` và `third-party-libraries` lại yêu cầu PDFKit), nên nếu top-k chỉ trúng một phía thì LLM sẽ trả lời phiến diện.

---

## 2. Chunking, BM25, flat RAG

So sánh `fixed_chunks` (1200 ký tự, overlap 200) và `heading_chunks` (theo heading + breadcrumb) trên 23 câu có gold page (trích 8 câu tiêu biểu, tổng cộng `fixed` đưa đủ toàn bộ gold pages vào top-6 ở **19/23** câu, còn `heading` đạt **20/23** câu):

| Câu hỏi | Loại | Gold page(s) | `fixed` top-6 đủ gold? | `heading` top-6 đủ gold? |
|---|---|---|---|---|
| `q01` | single_hop | `graph-nexus-integrations-webgl` | Có | Có |
| `q04` | single_hop | `basics-combos`, `basics-layout-basics` | Có | Có |
| `q06` | multi_hop | `features-self-links`, `features-graph-centrality` | Có | Có |
| `q09` | cross_component | `basics-map-mode`, `basics-combos` | Không | Không |
| `q10` | cross_component | `features-3d-view`, `basics-map-mode` | Không | Không |
| **`q11`** | **conflict** | `features-pdf-export`, `about-security`, `third-party-libraries` | **Không** | **Có** |
| `q18` | multi_hop | `about-deprecation-process`, `installing-upgrading` | Không | Không |
| `q23` | multi_hop | `about-performance`, `basics-combos`, `basics-layout-basics` | Có | Có |

**Vai trò của breadcrumb và tokenizer tách `camelCase`:**
- **Breadcrumb** (`Title > H2 > H3`) giữ ngữ cảnh phân cấp ở đầu mỗi chunk (vd một mục con `## Dependencies` đứng độc lập sẽ không chứa từ `"PDF Export"` trong thân, nhưng nhờ breadcrumb `PDF Export > Dependencies`, BM25 khớp được truy vấn về PDF export — đây chính là lý do `heading` thắng `fixed` ở `q11`).
- **Tokenizer tách `camelCase` và `dotted.names`** (`GraphNexus.webGLSupport()` → `graphnexus.webglsupport`, `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp câu hỏi diễn đạt bằng tiếng Anh tự nhiên (`"WebGL support"`) vẫn khớp trực tiếp với tên hàm API viết liền trong tài liệu.

---

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động (`action(arg) [+added]`) | Dừng vì |
|---|---:|---|---|
| `q01` (single_hop) | 1 | `answer()` | Judge đánh giá ngữ cảnh bước đầu đã đủ (`sufficient=True`) |
| `q25` (unanswerable) | 2 | `search("Graph Nexus Svelte installation") [+4]` → `answer()` | Bổ sung ngữ cảnh ở bước 1, bước 2 judge chọn `answer` (và generator từ chối trả lời đúng chuẩn) |
| `q24` (unanswerable) | 2 | `search("Graph Nexus commercial license cost per developer seat") [+2]` → `search(...) [+0]` | Bị kẹt (`added=0`), vòng lặp tự dừng với `sufficient=False`, generator từ chối `"The documentation does not cover this."` |

- **Nhận xét hành vi:** Ở các câu `q09`, `q10`, `q11`, judge fast (`openai/gpt-oss-20b`) có xu hướng dừng sớm ngay bước 1 (`sufficient=True`) mà không gọi `follow_links`, vì snippet đầu tiên trông đã hợp lý dù còn thiếu trang đối chiếu.
- **Chi phí so với `flat`:** `agentic` tốn trung bình **2,1 lời gọi LLM/câu** (so với **1,0** của `flat`), **1.725 token vào / 158 token ra** (so với **1.047 / 68** của `flat`, tức tăng ~1,65× token vào, ~2,3× token ra và **2× chi phí/câu**: \$0,0004 vs \$0,0002).

---

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được trong `data/wiki/_lint.md`:**
  - `map-mode`: `CONFLICT: "Graph Nexus has no runtime dependencies." [site] vs. "Nexus includes extra dependencies for map mode and PDF export." [graph-nexus-installing-using-graph-nexus-with-plain-javascript]`
  - `map-mode`: `CONFLICT: "Graph Nexus has no runtime dependencies." [site] vs. "Leaflet.js must be loaded before showing the map to support map mode." [graph-nexus-basics-map-mode]`
- **Kiểm tra trên trang gốc (`data/raw/`):**
  - `site.md` thực sự ghi `"- No runtime dependencies"` và `"No. The package has no runtime dependencies. Map mode uses Leaflet, which ships inside the package..."`.
  - `graph-nexus-basics-map-mode.md` ghi `"To support map mode, you need to load Leaflet.js into the page before showing the map."`.
  - Về mâu thuẫn PDF (`q11`): `graph-nexus-features-pdf-export.md` (mục `## Dependencies`) tuyên bố không có dependency ngoài, trong khi `graph-nexus-about-security.md` ghi rõ `"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins"`. Trong lần biên dịch này, bài `data/wiki/export.md` bị cắt ở giới hạn token trước mục `## Conflicts and caveats` nên `_lint.md` bắt được mâu thuẫn runtime dependency ở `map-mode` nhưng bỏ sót dòng `CONFLICT:` riêng cho PDF ở `export.md`.
- **Chi phí index wiki (`out/index_costs.json`):** **22 lời gọi** compile topic (`MODEL_STRONG`), **60.060 token vào / 32.182 token ra**, thời gian LLM **611,6s**, chi phí ước tính **\$0,0283** (chưa tính 110 lời gọi `page_notes` ở bước enrich đã được lưu sẵn vào `out/page_notes.json` trước đó).

---

## 5. Knowledge graph

Tổng quy mô đồ thị đầy đủ (`out/graph.json`): **1.094 node**, **3.610 cạnh**.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Nodes: `Page` (110), `Section` (11), `Symbol` (266), `Object` (11) | 398 | deterministic |
| Nodes: `Feature` (179), `Option` (156), `Value` (128), `Method` (87), `Library` (44), `Component` (39), `Event` (35), `Mode` (28) | 696 | llm |
| Edges: `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | 1.242 | deterministic |
| Edges: `REQUIRES` (220), `CONFIGURED_BY` (218), `PART_OF` (149), `DEFAULT_IS` (98), `ALTERNATIVE_TO` (43), `INCOMPATIBLE_WITH` (34), `IGNORES` (27), `REPLACED_BY` (22) | 811 | llm |
| Edges: `MENTIONED_IN` (1.059), `RELATED` (498) | 1.557 | derived |

- **Tỉ lệ triple bị loại** (đo trên 841 triple thô trích từ 110/110 trang trong cache): **sai ontology 0,6%** (5/841), **sai evidence 2,5%** (21/841), chấp nhận 815 triple (96,9%).
- **3 triple hữu ích nhất:**
  1. `3D view -[INCOMPATIBLE_WITH]-> map mode` `[graph-nexus-features-3d-view]` (*"Map mode is always 2D: view3d is ignored while a map is shown"*) — trả lời thẳng `q10`.
  2. `PageRank -[IGNORES]-> self links` `[graph-nexus-features-self-links]` (*"centrality metrics (betweenness, closeness, eigenCentrality and pageRank) don't consider self links"*) — trả lời thẳng `q06`.
  3. `PDF export -[REQUIRES]-> PDFKit` `[graph-nexus-integrations-third-party-libraries]` (*"PDF export uses PDFKit"*) — kết hợp với `PDF chart export -[REQUIRES]-> PDFKit` `[graph-nexus-about-security]` giúp phát hiện mâu thuẫn `q11`.
- **1 triple sai lọt qua bộ lọc và lý do:**
  - `map mode -[INCOMPATIBLE_WITH]-> PDF export` `[graph-nexus-installing-upgrading]` (*"If you're using map mode or PDF export, you will also need to replace the following files"*).
  - **Vì sao lọt:** Bộ lọc chỉ kiểm tra tên quan hệ nằm trong `RELATIONS` (`INCOMPATIBLE_WITH` hợp lệ) và câu trích dẫn `evidence` có xuất hiện nguyên văn trên trang (`evidence_ok` trả về `True`), nhưng **không kiểm tra suy luận ngữ nghĩa (entailment)** xem câu trích dẫn có thực sự khẳng định hai thực thể xung khắc hay không.

---

## 6. GraphRAG

- **Phân tích `q11` (mâu thuẫn PDF):**
  - `flat` top-6 lấy được: `third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export` (recall 100%, nhưng vẫn chỉ chọn 1 phía nên bị chấm 0,5).
  - `graph` (với `HUB_DEGREE=40`) khởi hạt từ `ent:pdf export`, `ent:export`, `ent:nexus` + 3 trang BM25; mở rộng 2-hop thu được **198 node, 374 cạnh** (56 trang), và top-6 trang sau textualize là `features-chart-export`, `features-pdf-export`, `timeline-react-export`, `about-security`, `basics-architecture`, `installing-upgrading`. Nhờ đưa trực tiếp các cạnh `REQUIRES -> PDFKit` kèm nguồn `[about-security]` đặt cạnh đoạn văn từ `[features-pdf-export]`, cả `graph` và `hybrid` đều đạt **1,0** ở `q11`.
- **Thử nghiệm bỏ hub cut-off (`HUB_DEGREE = ∞`) trên `q11`:**
  - Subgraph phình gấp đôi từ **198 node / 374 cạnh (56 trang)** lên **398 node / 883 cạnh (93/110 trang = 84,5% toàn corpus!)**.
  - Các trang nhiều liên kết (hub như trang API) kéo theo các trang không liên quan (`graph-nexus-timeline-react-api` đẩy `graph-nexus-installing-upgrading` ra khỏi top-6), làm loãng ngữ cảnh và tăng nhiễu cho generator.

---

## 7. Benchmark

Bảng kết quả chính từ [out/benchmark.md](out/benchmark.md) (6 hệ thống × 25 câu, 0 lỗi):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 26% | 0% | 3.03 | 1.0 | 57 / 85 | 0.0001 | 0 |
| flat | 94% | 93% | 5.96 | 1.0 | 1047 / 68 | 0.0002 | 0 |
| agentic | 92% | 92% | 7.36 | 2.1 | 1725 / 158 | 0.0004 | 0 |
| wiki | 58% | 98% | 16.07 | 1.0 | 2265 / 83 | 0.0004 | 0 |
| graph | 78% | 78% | 29.26 | 1.0 | 2786 / 94 | 0.0005 | 0 |
| hybrid | 78% | 98% | 29.38 | 1.0 | 2789 / 90 | 0.0005 | 0 |

1. **Hệ thống thắng ở từng loại câu:**
   - `single_hop` (n=13): **`agentic` (100%)** và **`flat` (96%)** dẫn đầu nhờ BM25 + breadcrumb khớp chính xác tên API/option.
   - `multi_hop` (n=4) & `cross_component` (n=3): **`flat` (100%)** và **`agentic` (88% / 100%)** cao nhất; `graph`/`hybrid` đạt 83% ở `cross_component` (đúng trọn `q09`, `q10`) và 50% ở `multi_hop`.
   - `conflict` (n=1, `q11`): **`graph` và `hybrid` thắng tuyệt đối (100%)** so với `flat`, `agentic`, `wiki` (đều 50%) vì các triple có gắn nguồn giúp generator thấy rõ hai luồng thông tin.
   - `aggregation` (n=2): `flat`, `graph`, `hybrid` cùng đạt **75%** (`graph`/`hybrid` thắng `flat` ở `q07`: 1,0 vs 0,5).
   - `unanswerable` (n=2, `q24`–`q25`): mọi hệ thống có retrieval đều đạt **100%** (so với `closed_book` 50%).

2. **Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai:**
   - Không hoàn toàn. `wiki` và `hybrid` cùng đạt **gold-page recall 98%** (cao nhất bảng), nhưng accuracy chỉ đạt **58%** (`wiki`) và **78%** (`hybrid`), thấp hơn `flat` (recall 93%, accuracy 94%).
   - Ví dụ cụ thể: ở `q07`, `agentic` có recall **100%** nhưng trả lời `"The documentation does not cover this."` (score **0,0**); ở `q06` và `q19`, `graph`/`hybrid` có recall **100%** nhưng score **0,0** vì ngữ cảnh dài chứa nhiều triple/đoạn nhiễu khiến generator 7B (`allam-2-7b`) tập trung sai trọng tâm (trả lời cách bật `selfLinks` thay vì ảnh hưởng lên PageRank).

3. **Điểm hoà vốn (break-even) của `wiki` và `graph`:**
   - Công thức: `N = Index_Cost / (Cost_flat - Cost_sys)`.
   - Ở benchmark này: `Cost_flat` = **\$0,0002/câu**, trong khi `Cost_wiki` = **\$0,0004/câu** (2.265 token vào) và `Cost_graph` = **\$0,0005/câu** (2.786 token vào) đều **đắt hơn `flat` ở mỗi lần truy vấn** do prompt dài hơn (~2,2–2,7× token vào).
   - Vì mẫu số `(Cost_flat - Cost_sys) < 0`, **wiki và graph KHÔNG BAO GIỜ hoà vốn về chi phí token so với `flat`** trên cấu hình này (tốn thêm \$0,0283–\$0,0352 chi phí index ban đầu + tốn thêm \$0,0002–\$0,0003 cho mỗi câu hỏi). Đầu tư index chỉ hợp lý nếu giá trị của việc phát hiện mâu thuẫn (`q11`) hoặc tổng hợp có cấu trúc vượt chi phí vận hành.

4. **Kiểm tra tay 5 câu của judge & thiên lệch:**
   - Kiểm tra 5 kết quả: `flat q07` (judge 0,5 — **đồng ý**, thiếu Betweenness), `flat q11` (judge 0,5 — **đồng ý**, chỉ chọn 1 phía), `graph q11` (judge 1,0 — **không đồng ý**, câu trả lời chỉ nói PDFKit là optional chứ chưa chỉ thẳng mâu thuẫn giữa 2 trang, đáng 0,5), `agentic q07` (judge 0,0 — **đồng ý**), `graph q06` (judge 0,0 — **đồng ý**). → **Đồng ý 4/5 (80%)**.
   - **Thiên lệch:** Khi judge cùng model với generator có nguy cơ **self-preference bias** (tự ưu tiên văn phong của chính mình) và **verbosity bias** (ưu tiên câu dài hơn dù nội dung mơ hồ, như trường hợp `graph q11` được `allam-2-7b` chấm rộng tay).

5. **Ý nghĩa thống kê (Bootstrap 95% CI, 1.000 lần lấy mẫu lại 25 câu):**
   - `flat - agentic`: **[-4,0%, +8,0%]** (chứa 0 → chênh lệch 2 điểm % chưa có ý nghĩa thống kê).
   - `flat - graph`: **[+2,0%, +32,0%]** (không chứa 0 → `flat` vượt có ý nghĩa trong thiết lập hiện tại).
   - `flat - wiki`: **[+18,0%, +56,0%]** (không chứa 0); `graph - wiki`: **[0,0%, +40,0%]** (sát ngưỡng 0).
   - **Giới hạn:** Cỡ mẫu nhỏ (25 câu, đặc biệt `conflict` chỉ có n=1); chạy 1 lần; giá `PRICE_*` trong `.env` là giá tham khảo (placeholder \$0,15/\$0,60 per 1M); và do giới hạn **200K TPD/model** của Groq free tier, `closed_book`/`flat`/`agentic`/`wiki(q01–q19)` chạy trên `qwen/qwen3.8-27b` còn `wiki(q20–q25)`/`graph`/`hybrid` chạy trên `allam-2-7b` (cắt ngữ cảnh 8.000 ký tự để vừa context window 4K), nên một phần chênh lệch accuracy giữa `flat` (94%) và `graph`/`hybrid` (78%) đến từ khác biệt năng lực model 27B vs 7B chứ không thuần tuý do kiến trúc retrieval.

---

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (dùng `heading_chunks` có breadcrumb + BM25 tách `camelCase`) làm hệ thống mặc định**, kết hợp **kiểm định định kỳ bằng `wiki` / Knowledge Graph offline để phát hiện mâu thuẫn tài liệu**, vì số liệu mục 7 cho thấy `flat` đạt accuracy cao nhất (**94%**, recall **93%**), nhanh nhất (**5,96s**) và rẻ nhất (**\$0,0002/câu**, không tốn phí index). Ngược lại, `agentic` đắt gấp đôi (\$0,0004/câu) mà accuracy không khác biệt có ý nghĩa thống kê (CI [-4%, +8%]), còn `graph`/`hybrid` tốn thêm chi phí index và 2,7× token vào mỗi câu hỏi. Tuy nhiên, khả năng chỉ ra mâu thuẫn (`q11`: `graph`/`hybrid` 100% vs `flat` 50%) và phát hiện 16 trang gần trùng cho thấy nên chạy pipeline wiki/KG như một công cụ **CI/lint tài liệu** cho đội ngũ viết docs thay vì bắt mọi truy vấn người dùng đều phải trả tiền mở rộng đồ thị."*
