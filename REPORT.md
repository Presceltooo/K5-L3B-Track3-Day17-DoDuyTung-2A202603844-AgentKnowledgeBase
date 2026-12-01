# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Đỗ Duy Tùng · **MSSV:** 2A202603844 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=openai/gpt-4.1-mini`, `MODEL_FAST=openai/gpt-4.1-nano`

## 0. Đọc repo (mục 0.1)

1. **Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?**
   - Benchmark công bằng vì cả 6 hệ thống đều gọi chung hàm `llm.chat()` (cùng client, cùng `MODEL_STRONG` để sinh câu trả lời, cùng `max_tokens` mặc định) — chỉ khác nhau phần *ngữ cảnh* (`context`) đưa vào prompt. Thời gian cache hit cũng cộng lại `seconds` gốc đã lưu trong `out/cache/llm_cache.jsonl`.
   - Token của từng thread song song được ghi vào biến `threading.local()` (`_local.usage`). Khi `llm.imap()` / `llm.pmap()` chạy trên `ThreadPoolExecutor`, kết quả `Usage` của mỗi worker thread được reset sau khi xong việc và cộng dồn về `Usage` của thread cha qua `_merge(parent, child)` dưới bảo vệ của `_lock` (`threading.Lock()`).

2. **Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?**
   - Mỗi trang markdown trong `data/raw/<slug>.md` có frontmatter gồm: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`.
   - `links` và `next` được dùng trong **Part 3** (`tool_follow_links` của Agentic RAG) để agent lần theo trang liên kết; toàn bộ `section`, `prev`, `next`, `links`, `symbols` được dùng trong **Part 5** (`deterministic_layer`) để dựng node/cạnh cấu trúc (`IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF`) mà không tốn lời gọi LLM.

3. **Các loại câu hỏi trong `questions.json`; loại nào đoán `flat` RAG sẽ thua?**
   - 25 câu hỏi gồm 6 loại: `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1).
   - Dự đoán `flat` RAG sẽ thua ở nhóm **`multi_hop`**, **`cross_component`**, **`conflict`** (chỉ lấy top-k cục bộ nên dễ thiếu vế thứ 2 hoặc chọn một phía mâu thuẫn như `q11`), và **`unanswerable`** (dễ bịa câu trả lời nếu không có cơ chế kiểm tra đủ ngữ cảnh).

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |

Trang dài nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) / ngắn nhất: `examples-teammessages` (105 ký tự) · Số cặp gần trùng (Jaccard ≥ 0,5 khác section): **16 cặp** (`timeline-js-*` vs `timeline-react-*`) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` / `Chart.merge` / `Chart.options` / `Chart.setProperties` / `Graph.neighbours` (6).

**Nhận xét:** Corpus có mức độ trùng lặp cao giữa `timeline-js` và `timeline-react` (16 cặp gần giống nhau dễ chiếm hết top-k của chunk retrieval), đồng thời nhiều quy tắc quan trọng bị rải rác qua nhiều trang khác section (ví dụ `map-mode` + `3d-view`, `self-links` + `graph-centrality`) hoặc mâu thuẫn chéo (PDF Export vs Security/Third-party Libraries), khiến việc lấy top-k đoạn rời rạc dễ thiếu mảnh ghép hoặc thiên lệch một phía.

## 2. Chunking, BM25, flat RAG

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| `q03` | `graph-nexus-basics-layout-basics` | Có (1/1) | Có (1/1) |
| `q06` | `self-links`, `graph-centrality` | Có (2/2) | Có (2/2) |
| `q08` | `graph-nexus-basics-map-mode` | Có (1/1) | Có (1/1) |
| `q11` | `pdf-export`, `about-security`, `third-party-libraries` | **Không (2/3)** | **Có (3/3)** |
| `q15` | `graph-nexus-features-3d-view` | Có (1/1) | Có (1/1) |
| `q19` | `graph-nexus-installing-upgrading` | Có (1/1) | Có (1/1) |

- **Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?** Breadcrumb (`Title > H2 > H3`) nhúng ngữ cảnh phân cấp vào từng chunk nhỏ nên ngay cả những đoạn ngắn (như bảng/ghi chú dưới `## Dependencies`) vẫn khớp được từ khóa chủ đề của trang. Tokenizer tách `GraphNexus.webGLSupport` thành cả token ghép lẫn từng phần (`graph`, `nexus`, `web`, `gl`, `support`) giúp truy vấn ngôn ngữ tự nhiên ("WebGL support") khớp chính xác với tên hàm/thuộc tính API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01` (dừng bước 1) | 1 | `answer(...)` | Judge đánh giá `sufficient=True` |
| `q14` (multi-part) | 2 | `search(...)` -> `search(...)` | Bị kẹt (lặp query, không thêm chunk mới) |
| `q24` (unanswerable) | 2 | `search(...)` -> `search(...)` | Bị kẹt (không có tài liệu giá, từ chối trả lời) |

- **Chi phí so với `flat`:** Trên 3 câu mẫu, `agentic` tốn **2–3 lời gọi LLM** (1–2 `fast` judge + 1 `strong` generate) và ~875–3.124 input tokens, so với `flat` chỉ tốn **1 lời gọi** `strong` (~550–1.069 input tokens) — tức tăng thêm ~1–2 call và gấp ~1,6–3,4× input tokens.

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được (trong `data/wiki/_lint.md` / `export.md`):**
  > `CONFLICT: PDF export requires no external libraries and is built into Nexus [examples-projecttimeline][graph-nexus-features-pdf-export][graph-nexus-best-practices-troubleshooting] vs PDF export uses third-party plugins PDFKit and SVG-to-PDFKit which must be imported [graph-nexus-about-security][graph-nexus-integrations-third-party-libraries].`
  - **Kiểm tra trên trang gốc:** Hoàn toàn chính xác — `graph-nexus-features-pdf-export.md` ghi không cần thư viện ngoài (bộ ghi tích hợp sẵn), trong khi `graph-nexus-about-security.md` và `graph-nexus-integrations-third-party-libraries.md` liệt kê `PDFKit` (và `SVG-to-PDFKit`) là thư viện bên thứ ba dùng cho xuất PDF.
- **Chi phí index wiki (`out/index_costs.json`):** `122` lời gọi LLM (`181.819` token vào / `43.543` token ra), thời gian LLM `607,4s`, chi phí ước tính **`$0.0801`** (với giá mặc định trong `config.py`). Đã gom 110 trang thành 22 chủ đề, phát hiện 16 trang gần trùng và 9 dòng `CONFLICT` ở bước lint.

## 5. Knowledge graph

Đồ thị đầy đủ (`out/graph.json`): **1.416 node** và **4.301 cạnh** (chi phí lớp LLM: `110` calls, `116.127` token vào / `74.185` token ra, `$0.1651`).

| Lớp / Thành phần | Loại chính | Số lượng |
|---|---|---|
| Lớp (a) `deterministic` | `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | **1.242 cạnh** |
| Lớp (b) `llm` | `CONFIGURED_BY` (367), `REQUIRES` (220), `PART_OF` (171), `DEFAULT_IS` (137), `ALTERNATIVE_TO` (60), `IGNORES` (57), `INCOMPATIBLE_WITH` (19), `REPLACED_BY` (8) | **1.039 cạnh** |
| Lớp (c) `derived` | `MENTIONED_IN` (1.446), `RELATED` (574) | **2.020 cạnh** |
| Nodes (1.416) | `Feature` (295), `Symbol` (266), `Option` (253), `Value` (207), `Page` (110), `Method` (97), `Library` (51), `Component` (44), `Event` (36), `Mode` (35), `Section` (11), `Object` (11) | **1.416 node** |

- **Tỉ lệ triple bị loại (trên 1.069 triple thô):** sai ontology `2,2%` (24 triple), sai evidence `0,6%` (6 triple); giữ lại `1.039` triple (`97,2%`).
- **3 triple hữu ích nhất:**
  1. `link-aggregation event -[REQUIRES]-> aggregateLinks` `[examples-aggregatedlinks]`
  2. `aggregateLinks -[REQUIRES]-> nested combos` `[examples-aggregatedlinks]`
  3. `chart.key-down event -[REQUIRES]-> chart element focus` `[graph-nexus-about-accessibility]`
- **1 triple yếu/sai lọt qua bộ lọc:** `3D data centre -[CONFIGURED_BY]-> Fog` (`[examples-view3d]`, evidence: `"Camera and look Auto rotate Fog Shading Reset camera"`). Nó lọt qua vì cụm từ khóa xuất hiện nguyên văn trên trang demo (`evidence_ok=True`) và quan hệ nằm trong `RELATIONS`, nhưng thực chất chỉ là nhãn nút bấm UI trong trang ví dụ chứ không phải API option thực sự.

## 6. GraphRAG

- **q11 (mâu thuẫn PDF):** Subgraph gồm **266 node, 522 cạnh**. Các trang vào top-`MAX_PAGES` (6 trang): `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-basics-architecture`, `graph-nexus-timeline-react-export`, `graph-nexus-timeline-js-export`, `graph-nexus-timeline-js-api`. So với top-6 của `flat` (đã bắt được cả 3 trang gold nhờ breadcrumb), `graph` giữ được 2/3 trang gold chính (`pdf-export` và `about-security`) nhưng bị chiếm chỗ bởi các trang `timeline-*-export` qua node `ent:export`.
- **Bỏ hub cut-off (`HUB_DEGREE=40`):** Số node mở rộng tăng gần gấp đôi từ **266 → 514 node** và cạnh tăng từ **522 → 1.149 cạnh**, kéo theo nhiều trang không liên quan từ các hub lớn như `ent:nexus` và làm loãng top `MAX_FACTS` / `MAX_PAGES`.

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu · generator & judge: `openai/gpt-4.1-mini` · giá `strong 0.4/1.6`, `fast 0.1/0.4` USD/1M tokens):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| `closed_book` | 36% | 0% | 2.87 | 1.0 | 52 / 48 | 0.0001 | 0 |
| `flat` | 98% | 93% | 3.11 | 1.0 | 1005 / 86 | 0.0005 | 0 |
| `agentic` | 98% | 94% | 6.80 | 2.5 | 2349 / 163 | 0.0007 | 0 |
| `wiki` | 68% | 98% | 2.93 | 1.0 | 1696 / 86 | 0.0008 | 0 |
| `graph` | 98% | 78% | 3.19 | 1.0 | 2735 / 86 | 0.0012 | 0 |
| `hybrid` | 94% | 98% | 3.32 | 1.0 | 2890 / 86 | 0.0013 | 0 |

Theo loại câu: `flat`, `agentic`, `graph` đều đạt **100%** ở `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2); riêng `conflict` (`q11`) chỉ `wiki` đạt **100%**, còn các hệ khác đạt **50%**.

1. **Hệ thống thắng ở từng loại câu & vì sao:**
   - Nhóm `single_hop`, `multi_hop`, `cross_component`, `aggregation`, `unanswerable`: **`flat`, `agentic`, `graph` đồng hạng nhất (100%)**. Nhờ `heading_chunks` giữ breadcrumb và `tokenize` tách `camelCase`/`dotted.names`, BM25 đưa được đúng trang vào top-6 ngay từ đầu (ví dụ `q06`, `q10`, `q23`).
   - Nhóm `conflict` (`q11`): **`wiki` thắng tuyệt đối (100% vs 50%)** vì bước `compile_topic` đã đối chiếu chéo và ghi tường minh dòng `CONFLICT:` giữa `pdf-export` và `about-security` / `third-party-libraries`, trong khi `flat`/`graph` dù có recall cao vẫn tổng hợp theo hướng dung hòa hoặc thiên về một phía.
2. **Recall có giải thích được accuracy không?**
   - **Không hoàn toàn.** `wiki` có gold-page recall cao nhất (**98%**) nhưng accuracy chỉ đạt **68%**. Nguyên nhân là *lossy compression*: `page_notes()` giới hạn 10 atomic facts/trang nên đánh rơi các chi tiết nhỏ như giá trị mặc định `lens`/`grid` (`q04`), mốc `Leaflet 1.3.4` (`q08`), `focal distance = 1500` (`q15`), hay danh sách 17 ngôn ngữ WebGL không hỗ trợ (`q21`). Ngược lại, `graph` chỉ đạt `78%` recall nhưng vẫn đạt `98%` accuracy nhờ các `Facts` có `evidence` trích nguyên văn bù đắp phần trang bị thiếu.
3. **Điểm hòa vốn của `wiki` / `graph`:**
   - Chi phí index một lần: `wiki` = `$0.0801` (122 calls), `graph` = `$0.1651` (110 calls).
   - Chi phí mỗi câu hỏi: `flat` = `$0.0005/q`, trong khi `wiki` = `$0.0008/q` và `graph` = `$0.0012/q` (đều **đắt hơn** `flat` do context dài hơn). Vì không tiết kiệm được chi phí query theo từng câu, **`wiki` và `graph` không bao giờ hòa vốn về mặt token/chi phí** so với `flat` trên corpus này.
4. **Kiểm tra tay 5 câu của judge & Bootstrap 95% CI:**
   - Kiểm tra tay 5 câu (`flat q11`, `wiki q11`, `wiki q04`, `graph q23`, `closed_book q04`): đồng ý **4/5 (80%)**. Câu sai của judge là `closed_book q04`: mô hình trả lời `"circular layout"` thay vì `"lens"`, nhưng judge vẫn chấm `1.0` — minh họa thiên lệch tự ưu tiên văn phong trôi chảy khi judge dùng chung model (`gpt-4.1-mini`) với generator.
   - Bootstrap 95% CI (1.000 lần): `flat - closed_book`: `[48.0%, 76.0%]` (vượt trội rõ rệt); `flat - wiki`: `[12.0%, 46.0%]`; `graph - flat`: `[0.0%, 0.0%]` (chưa có bằng chứng khác biệt); `hybrid - flat`: `[-10.0%, 0.0%]`.
   - *Giới hạn:* Cỡ mẫu nhỏ (25 câu, `conflict` chỉ có 1 câu, `aggregation` 2 câu), chạy 1 lần, judge cùng họ/model với generator, và giá token lấy theo cấu hình `.env`.

### Phần mở rộng (Bonus): Global Summaries (Louvain)
- Dựng **20 cộng đồng** bằng `networkx.community.louvain_communities` trên đồ thị ngữ nghĩa ([global_rag.py](file:///home/dtc/ws/VinAI/Track3/Day17/K5-L3B-Track3-Day17-DoDuyTung-2A202603844-AgentKnowledgeBase/kb/global_rag.py), lưu `out/community_summaries.json`).
- Đo trên 2 câu `aggregation`: `q07` = `0.0` (`$0.00085`, 1.566 in / 139 out) và `q21` = `0.0` (`$0.00058`, 1.430 in / 8 out) — trung bình **0%** so với **100%** của `flat`/`graph`.
- **Giải thích:** Hai câu `aggregation` trong bộ test thực chất là tra cứu danh sách/bảng trên **một trang đơn** (`graph-centrality` và `webgl`), không phải câu hỏi tổng hợp chủ đề toàn corpus; tóm tắt cộng đồng từ triple bị nén mất chi tiết liệt kê (17 ngôn ngữ và hành vi hướng cạnh của `eigencentrality`).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (chunk theo heading + breadcrumb + BM25 tách `camelCase`) làm mặc định**, kết hợp một bước **compile wiki `_lint.md` định kỳ** để phát hiện mâu thuẫn giữa các trang tài liệu, vì `flat` đạt **98% accuracy** với chi phí thấp nhất (`$0.0005/q`, `0` chi phí index) và không thua `graph` (`98%`, `$0.0012/q` + `$0.1651` index) trên các câu hỏi kỹ thuật thường gặp; chỉ nâng cấp lên `agentic` hoặc `graph` khi corpus có nhiều liên kết đa bước phức tạp mà BM25 không phủ được trong top-k."*
