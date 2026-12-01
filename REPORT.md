# Báo cáo Day 17 — Agent Knowledge Base

**Họ tên:** Do Minh Hoang · **MSSV:** 2A202603554 · **Ngày chạy:** 01/12/2026.  
**Provider:** OpenRouter (`LLM_PROVIDER=openai`); cả `MODEL_STRONG` và `MODEL_FAST` dùng `upstage/solar-mini-4-5`; BM25 thuần, không embedding. **Kiểm tra:** 20/20 test; đủ 6 hệ thống × 25 câu, không lỗi thực thi. Sau khi sửa index, chạy lại toàn bộ câu của hệ thống liên quan; các bảng dùng bản ghi mới nhất, không chọn kết quả theo điểm.

## 0. Đọc repo

Các hệ thống retrieval dùng chung generator, prompt trả lời và model; `closed_book` là đối chứng không context. `llm.imap` đếm usage riêng từng worker rồi cộng về thread gọi dưới lock. Benchmark chốt usage trước judge nên chi phí chấm không nằm trong chi phí trả lời. Cache replay token/thời gian gốc; latency không phải thời gian đọc cache.

Trang có `url`, `title`, `section`, `prev/next`, `links`, `symbols`, `markdown`; loader thêm `slug`. Metadata tạo `NEXT`, `LINKS_TO`, `MENTIONS`, `MEMBER_OF`; `follow_links` dùng links và next. `prev` được lưu nhưng không tạo cạnh riêng. Bộ câu hỏi: 13 single-hop, 4 multi-hop, 3 cross-component, 2 aggregation, 1 conflict, 2 unanswerable. Giả thuyết ban đầu: flat dễ thiếu một vế khi câu hỏi cần nhiều trang; kết quả dưới đây kiểm tra giả thuyết đó.

## 1. Corpus

Đếm trên `markdown`, không tính metadata, bằng `python -m kb.experiments`:

| Section | Trang | Section | Trang |
|---|---:|---|---:|
| about | 5 | basics | 8 |
| best-practices | 7 | examples | 13 |
| features | 12 | graph-nexus | 3 |
| installing | 10 | integrations | 6 |
| site | 1 | timeline-js | 24 |
| timeline-react | 21 | **Tổng** | **110** |

Dài nhất: `graph-nexus-timeline-js-api` — 41.246 ký tự; ngắn nhất: `examples-teammessages` — 105. Có **16 cặp** khác section có Jaccard shingle 5 từ ≥ 0,5 và **16 trang bản sao** sau chọn canonical. Symbol phổ biến: `Chart.load` 12 trang; `Chart.layout` 10; `Chart.foreground` 8; `Chart.expand`, `Chart.setProperties`, `Chart.options`, `Chart.merge`, `Graph.neighbours` cùng 6. Trang API dài và bản sao JS/React có thể chiếm nhiều chunk top-k; thông tin nhiều trang và mâu thuẫn PDF làm một đoạn đơn lẻ chưa đủ bằng chứng.

## 2. Chunking, BM25 và RRF

So sánh top-6 **chunk**, khử trùng slug rồi tính page recall; gold chỉ dùng ở bước đánh giá. Fixed: 499 chunk, trung vị 1.200 ký tự. Heading: 809 chunk, trung vị 386; lớn nhất 2.581 vì giữ nguyên code block.

| Câu | Gold | Fixed tìm được | Heading |
|---|---|---:|---:|
| q01 | WebGL | 1/1 | 1/1 |
| q09 | map mode, combos | 1/2 | 1/2 |
| q11 | PDF, security, third-party | 2/3 | 3/3 |
| q14 | migration React/JS | 2/2 | 2/2 |
| q18 | deprecation, upgrading | 1/2 | 1/2 |

Trên 23 câu có gold, recall trung bình **92,03% → 93,48%**; hai unanswerable trả `None`. Toàn bộ chênh lệch đến từ q11: heading thêm trang PDF Export. Breadcrumb giữ chủ đề khi cắt đoạn; tokenizer vừa giữ tên API vừa tách camelCase/dotted names. BM25 chuẩn hóa độ dài; RRF cộng nghịch đảo thứ hạng, không gộp trực tiếp thang điểm BM25/embedding. Lần này không bật embedding nên RRF chỉ được kiểm tra offline.

## 3. Agentic loop

Loop bắt đầu bằng search, judge nhận question/evidence/history, gộp evidence theo ID, giới hạn context 14.000 ký tự. Các trace thật:

| Trường hợp | Bước | Hành động và lý do dừng |
|---|---:|---|
| q01 | 1 | answer; sufficient=true |
| q07 | 2 | open_page(centrality) → answer; từ thiếu sang đủ |
| q24 | 2 | search → search; lượt sau không thêm evidence, dừng stuck, từ chối |
| Điều hướng Map mode, ngoài bộ 25 | 2 | follow_links(map-mode) → answer; sufficient=true |

Trong 25 câu benchmark không có action follow_links; dòng cuối là thí nghiệm bổ sung yêu cầu xem các trang được liên kết, không được tính vào accuracy. q25 dùng hết 4 bước, sufficient=false, 5 lời gọi và từ chối. Trung bình agentic **2,28 calls** so với flat 1; tăng **1.031,08 token vào/43,88 token ra** mỗi câu, chi phí khoảng **1,90 lần**, nhưng điểm giảm 94% → 92%. q11 bị judge retrieval tuyên bố đủ quá sớm; đủ ngữ cảnh theo controller không bảo đảm câu trả lời đúng.

## 4. Compiled wiki

Đã sinh **22 chủ đề**, lọc topic đóng, loại 16 trang gần trùng, đưa member và related facts kèm nguồn vào prompt. Có **46 dòng ứng viên CONFLICT**, không phải 46 mâu thuẫn đúng hoặc độc lập. Ví dụ dòng nguyên văn từ `dependencies-security.md`:

> - CONFLICT: [graph-nexus-features-pdf-export] says "The PDF writer is built into Nexus and requires no extra dependencies, imports or script tags", while [graph-nexus-about-security] and [graph-nexus-integrations-third-party-libraries] say PDF export requires importing PDFKit (and optionally SVG-to-PDFKit) as third-party plugins.

Đã kiểm chứng với [Dependencies của PDF](data/raw/graph-nexus-features-pdf-export.md) và chú thích [Security](data/raw/graph-nexus-about-security.md). Ngược lại, wiki còn gắn CONFLICT cho khác biệt giữa định dạng ảnh và định dạng export: đó là false positive, cần duyệt tay. q11 wiki trả lời nêu cả hai phía; q01 wiki có nguồn WebGL nhưng vẫn từ chối, cho thấy biên dịch/đoạn được chọn có thể làm mất API quan trọng.

Index wiki: **133 calls**, **213.560/65.614 token vào/ra**, **503,4 giây LLM cộng dồn**, **$0,004760**. Usage từng trang được giữ khi chạy tiếp từ smoke test; lỗi JSON được thử lại có giới hạn. Đã kiểm tra dựng lại wiki từ cache cho tệp giống hệt và không gọi provider; nạp cache được khóa để tránh luồng khác đọc khi chưa nạp xong.

## 5. Knowledge graph

Graph cuối: **1.208 node, 3.999 cạnh**. Node theo loại: Page 110; Section 11; Symbol 266; Object 11; Feature 253; Method 84; Option 158; Event 29; Library 53; Mode 59; Component 43; Value 131. Theo lớp: **deterministic 1.242**, **LLM 978**, **derived 1.779** cạnh.

| Quan hệ | Cạnh | Quan hệ | Cạnh |
|---|---:|---|---:|
| IN_SECTION | 110 | NEXT | 95 |
| LINKS_TO | 347 | MENTIONS | 434 |
| MEMBER_OF | 256 | REQUIRES | 400 |
| CONFIGURED_BY | 102 | DEFAULT_IS | 173 |
| ALTERNATIVE_TO | 83 | REPLACED_BY | 34 |
| INCOMPATIBLE_WITH | 24 | IGNORES | 25 |
| PART_OF | 137 | MENTIONED_IN | 1.247 |
| RELATED | 532 | | |

Trong **990 candidate**, giữ 978: loại ontology **3/990 = 0,30%**, evidence **7/990 = 0,71%**, sai hình dạng 1 và trùng 1. Có 49 trường type lạ được chuẩn hóa về Feature; không tính chúng là triple bị loại. Sau thử lại/sửa cú pháp, không còn trang lỗi parse; triple sau sửa vẫn qua cùng bộ lọc ontology/evidence. Index graph: **113 calls**, **147.283/62.961 token**, **253,0 giây LLM cộng dồn**, **$0,003991**.

Ba triple hữu ích: `map mode —REQUIRES→ Leaflet.js` ([map-mode](data/raw/graph-nexus-basics-map-mode.md)); `degrees function —IGNORES→ self links` ([self-links](data/raw/graph-nexus-features-self-links.md)); `map mode —INCOMPATIBLE_WITH→ view3d` ([3D view](data/raw/graph-nexus-features-3d-view.md)). Một lỗi lọt lọc: `chart.layout —REQUIRES→ chart.layout`, cũng ở 3D view. Evidence là đoạn gọi layout, nhưng không suy ra quan hệ tự phụ thuộc. Từ trùng và ontology hợp lệ chưa chứng minh quan hệ đúng. SIMILAR_TO đã triển khai, không bật trong benchmark chính.

## 6. GraphRAG

q11 có seed `pdf export`, `export`, `Nexus` và ba trang BM25. Với cut-off 40, BFS 2 hop đạt **257 node/497 cạnh, 67 trang**; bỏ cut-off đạt **339 node/765 cạnh, 89 trang**. Cả hai đến được PDF Export, Security, Third-party Libraries và Upgrading; flat heading top-6 cũng có đủ ba gold page.

Do giới hạn 40 facts/6 passages, hai cấu hình cho **context hoàn toàn giống nhau**, nên câu trả lời cũng giống. Generator vẫn chọn phía PDFKit, không nêu mâu thuẫn: kiểm tra tay 0,5, dù judge tự động cho 1. Hub cut-off giảm đồ thị phải duyệt nhưng lần này chưa thay chất lượng context cuối. Seed chung “Nexus” vẫn được mở rộng theo ngoại lệ dành cho seed; đây là một nguồn nhiễu. Danh sách trang và context đầy đủ được tái tạo trong `out/graph_analysis.json`.

## 7. Benchmark, chi phí và độ tin cậy

Bảng từ [out/benchmark.md](out/benchmark.md), điểm là trung bình mức 0/0,5/1, chưa phải độ chính xác nhị phân:

| System | Điểm | Recall | s/câu | Calls | Token vào/ra | USD/câu | Lỗi |
|---|---:|---:|---:|---:|---:|---:|---:|
| closed_book | 28% | 0% | 1,27 | 1,0 | 91/99 | 0,000005 | 0 |
| flat | 94% | 93% | 1,19 | 1,0 | 1.050/74 | 0,000013 | 0 |
| agentic | 92% | 92% | 1,78 | 2,3 | 2.081/118 | 0,000026 | 0 |
| wiki | 74% | 98% | 2,33 | 1,0 | 1.989/72 | 0,000023 | 0 |
| graph | 92% | 98% | 1,73 | 1,0 | 2.689/74 | 0,000030 | 0 |
| hybrid | 90% | 100% | 0,96 | 1,0 | 2.777/71 | 0,000031 | 0 |

**Theo loại câu:** single-hop: flat/agentic cùng 96,15%; multi-hop: flat/agentic/graph/hybrid cùng 100%; cross-component: flat/graph 100%; aggregation: agentic/hybrid 100%; conflict: wiki/graph được judge chấm 100%; unanswerable: cả sáu 100%. q07 open_page giúp agentic từ điểm flat 0,5 lên 1; q11 wiki thể hiện mâu thuẫn rõ hơn flat. Điểm graph q11 cần điều chỉnh cách diễn giải theo kiểm tra tay dưới đây. Recall không giải thích hết điểm: hybrid q03 có recall 100% nhưng từ chối sai; wiki q09 recall 100% nhưng điểm 0. Trích một fact từ trang không có nghĩa đã giữ đủ mọi ý cần trả lời.

**Hòa vốn:** `ceil(index / (cost_flat − cost_system))`. Chi phí flat chính xác là $0,000013478/câu; wiki $0,0000227784, graph $0,0000298568, hybrid $0,0000306184. Hiệu tiết kiệm đều âm, nên **không có hòa vốn theo chi phí** ở cấu hình này. Giá niêm yết [Solar Mini 4.5](https://openrouter.ai/upstage/solar-mini-4-5), kiểm tra 01/12/2026: $0,01/$0,04 mỗi triệu token vào/ra. Đây là ước tính cho index/kết quả đang dùng, không phải tổng hóa đơn thử model; không gồm judge, thử nghiệm phụ, discount prompt cache hoặc phí mua credit.

**Bootstrap ghép cặp:** 1.000 mẫu có hoàn lại trên 25 câu, seed 42, hiệu so với flat; đơn vị điểm phần trăm:

| Hệ thống | Hiệu điểm | Khoảng 95% |
|---|---:|---|
| agentic | −2 | [−12; +8] |
| graph | −2 | [−10; +4] |
| hybrid | −4 | [−16; +4] |
| wiki | −20 | [−36; −4] |

Chênh 2–4 điểm % chưa đủ chứng minh flat hơn agentic/graph/hybrid; các khoảng đều chứa 0. Wiki thấp hơn trên mẫu này. Mỗi nửa điểm ở một câu đã đổi trung bình 2 điểm %.

**Đối chiếu tay bởi trợ lý:** chọn 5 trường hợp để chẩn đoán, không phải mẫu ngẫu nhiên:

| Câu/hệ thống | Judge | Đối chiếu | Nhận xét |
|---|---:|---:|---|
| q01 flat | 1 | 1 | Đúng API WebGL |
| q11 flat | 0,5 | 0,5 | Bỏ sót mâu thuẫn |
| q18 flat | 1 | 0,5 | Thiếu nhịp major mỗi năm; reason tự thêm ý này |
| q10 agentic | 0 | 0 | Từ chối dù docs có câu trả lời |
| q11 graph | 1 | 0,5 | Score 1 nhưng chính reason nói chưa nêu mâu thuẫn |

Đồng ý **3/5 = 60%**; không dùng tỷ lệ này để ước lượng lỗi toàn bộ judge. Cùng model sinh và chấm có thể chia sẻ lỗi, bỏ sót ý hoặc ưu tiên cách diễn đạt của chính nó. Mẫu 25 câu định sẵn, model preview, một tập kết quả với cache replay và độ trễ provider biến động đều giới hạn khả năng khái quát. Không sửa điểm tự động để làm đẹp bảng.

## 8. Khuyến nghị

Với SDK tương tự, chọn heading BM25 làm baseline: điểm tự động 94%, chi phí thấp và không cần LLM khi index. Chưa có bằng chứng thống kê rằng graph/agentic cải thiện toàn bộ tập; graph có thêm chi phí và triple sai dù evidence hợp lệ. Wiki hữu ích để trình bày mâu thuẫn nhưng phải duyệt nguồn và đo mất mát thông tin khi biên dịch. Trước triển khai thật, mở rộng bộ câu hỏi, dùng judge độc lập và kiểm tra tay nhiều hơn; không chọn kiến trúc chỉ theo số node hay recall.
