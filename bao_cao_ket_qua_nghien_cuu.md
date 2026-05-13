# THÔNG TIN KẾT QUẢ NGHIÊN CỨU CỦA ĐỀ TÀI

**Tên đề tài:** Phát triển mô hình State Space đa phân đoạn kết hợp Gated CNN cho phân loại ảnh y tế

---

## 1. Tóm tắt đề tài

Phân loại ảnh y tế, đặc biệt là ảnh X-quang phổi, đóng vai trò then chốt trong quy trình chẩn đoán và sàng lọc bệnh lý hô hấp. Trong những năm gần đây, các phương pháp học sâu (deep learning) đã chứng minh tiềm năng vượt trội so với các kỹ thuật xử lý ảnh truyền thống trong bài toán này. Tuy nhiên, các kiến trúc phổ biến hiện nay vẫn tồn tại những hạn chế nhất định: mạng tích chập (CNN) gặp khó khăn trong việc mô hình hóa các phụ thuộc tầm xa (long-range dependencies) giữa các vùng tổn thương nằm phân tán trên ảnh phổi; mô hình Transformer tuy nắm bắt được quan hệ tầm xa nhưng có độ phức tạp tính toán bậc hai theo kích thước đầu vào, gây trở ngại cho triển khai thực tế; còn State Space Model (SSM) thuần túy lại thiếu khả năng trích xuất đặc trưng cục bộ tinh vi.

Xuất phát từ những hạn chế trên, đề tài này nghiên cứu và phát triển mô hình PVMedMambaCNN — một kiến trúc lai (hybrid architecture) kết hợp ba cơ chế xử lý bổ sung lẫn nhau trong cùng một khối tính toán. Cụ thể, mô hình tích hợp: (i) nhánh tích chập đa tỉ lệ (multi-scale convolution) kế thừa từ MedMamba để trích xuất đặc trưng cục bộ; (ii) nhánh State Space Model đa phân đoạn song song (Parallel SSM with Aggregation — PSSM-A), trong đó ảnh đặc trưng được chia thành nhiều phân đoạn chồng lấp, mỗi phân đoạn được xử lý bởi một instance SSM riêng biệt sử dụng phép quét chọn lọc (selective scan), sau đó tổng hợp bằng cơ chế attention liên phân đoạn; và (iii) nhánh Gated CNN lấy cảm hứng từ kiến trúc MambaOut, sử dụng cơ chế cổng (gating mechanism) kết hợp tích chập depthwise để kiểm soát luồng thông tin hiệu quả. Ba nhánh vận hành song song trên các tập con kênh đặc trưng khác nhau và được kết nối thông qua phép xáo trộn kênh (channel shuffle).

Mô hình được xây dựng theo kiến trúc phân tầng bốn giai đoạn với số kênh tăng dần [96, 192, 384, 768] và được đánh giá trên tập dữ liệu ảnh X-quang phổi chuẩn. Kết quả thực nghiệm cho thấy PVMedMambaCNN đạt chỉ số AUC (Area Under the ROC Curve) trên 0,99, vượt trội so với các mô hình baseline bao gồm CNN truyền thống và một số mô hình pretrained phổ biến. Các thí nghiệm ablation study xác nhận tính bổ sung hiệu quả giữa ba nhánh xử lý, trong đó nhánh PSSM-A đóng góp lớn nhất vào hiệu năng phân loại. Nghiên cứu mở ra hướng tiếp cận mới trong việc ứng dụng State Space Model kết hợp cơ chế cổng cho các bài toán phân loại ảnh y tế, đồng thời có tiềm năng mở rộng sang các dạng dữ liệu y tế khác.

---

## 2. Mục tiêu đề tài

Trong bối cảnh các phương pháp học sâu (deep learning) ngày càng được ứng dụng rộng rãi trong lĩnh vực phân tích ảnh y tế, việc xây dựng các mô hình có khả năng trích xuất đặc trưng hiệu quả từ ảnh X-quang phổi vẫn còn là một bài toán mở với nhiều thách thức. Các mô hình dựa trên mạng tích chập (CNN) truyền thống, mặc dù đã đạt được những kết quả đáng kể, vẫn tồn tại hạn chế trong việc mô hình hóa các phụ thuộc tầm xa (long-range dependencies) — vốn là yếu tố quan trọng khi phân tích các tổn thương lan tỏa trên ảnh X-quang phổi. Mô hình Transformer tuy khắc phục được hạn chế này nhưng lại đòi hỏi chi phí tính toán lớn, không phù hợp với triển khai thực tế tại các cơ sở y tế có hạ tầng hạn chế. Đề tài này đặt mục tiêu nghiên cứu và phát triển một kiến trúc lai mới, kết hợp State Space Model (SSM) đa phân đoạn với cơ chế Gated CNN, nhằm tận dụng đồng thời khả năng mô hình hóa chuỗi tầm xa của SSM và khả năng trích xuất đặc trưng cục bộ hiệu quả của CNN.

Các mục tiêu cụ thể của đề tài bao gồm:

1. **Xây dựng kiến trúc PVMedMambaCNN** — một mô hình lai ba nhánh song song (three-way hybrid) tích hợp nhánh tích chập đa tỉ lệ (MedMamba Conv), nhánh State Space Model đa phân đoạn song song (PSSM-A), và nhánh Gated CNN theo phong cách MambaOut, phục vụ bài toán phân loại ảnh X-quang phổi.

2. **Thiết kế và triển khai module Parallel SSM with Aggregation (PSSM-A)** với cơ chế phân chia ảnh đầu vào thành nhiều phân đoạn chồng lấp (overlapping segments), mỗi phân đoạn được xử lý bởi một instance SSM độc lập, sau đó tổng hợp bằng cơ chế attention liên phân đoạn (Cross-Segment Attention Aggregation).

3. **Đạt chỉ số AUC (Area Under the ROC Curve) tối thiểu 0,99** trên tập dữ liệu ảnh X-quang phổi chuẩn, đồng thời duy trì thời gian huấn luyện không vượt quá 90 phút mỗi epoch trên phần cứng phổ thông (1 GPU 16 GB).

4. **Thực hiện đánh giá so sánh có hệ thống** giữa mô hình đề xuất với các baseline bao gồm CNN truyền thống, các mô hình pretrained phổ biến (ResNet, EfficientNet), và các biến thể SSM thuần túy, trên cùng bộ dữ liệu và điều kiện thực nghiệm.

5. **Phân tích và đánh giá định lượng** đóng góp của từng thành phần kiến trúc (Conv branch, PSSM-A branch, Gated CNN branch) thông qua các thí nghiệm ablation study, nhằm làm rõ vai trò và mức độ ảnh hưởng của mỗi module đối với hiệu năng tổng thể.

---

## 3. Tính mới và sáng tạo

### 3.1. Tính mới về mặt mô hình

Đề tài đề xuất kiến trúc PVMedMambaCNN (Parallel Vision MedMamba with CNN and Gating) — một kiến trúc lai ba nhánh chưa từng được công bố trong các nghiên cứu trước đó về phân loại ảnh y tế. Kiến trúc này khác biệt căn bản so với các hướng tiếp cận hiện có ở chỗ: thay vì sử dụng đơn lẻ CNN, Transformer, hoặc SSM, mô hình đề xuất tổ chức ba nhánh xử lý song song trong cùng một khối (HybridBlock), mỗi nhánh đảm nhận một vai trò trích xuất đặc trưng riêng biệt. Nhánh Conv đa tỉ lệ (multi-scale convolution) chịu trách nhiệm nắm bắt đặc trưng cục bộ với các trường tiếp nhận khác nhau. Nhánh PSSM-A (Parallel SSM with Aggregation) mô hình hóa các phụ thuộc tầm xa thông qua cơ chế quét chọn lọc (selective scan) trên nhiều phân đoạn không gian. Nhánh Gated CNN, lấy cảm hứng từ kiến trúc MambaOut, sử dụng cơ chế cổng (gating mechanism) với tích chập depthwise để kiểm soát luồng thông tin một cách tinh vi. Ba nhánh được phân chia kênh theo tỉ lệ tối ưu (1/4 : 1/2 : 1/4) và kết nối thông qua phép xáo trộn kênh (channel shuffle) nhằm tăng cường tương tác liên nhánh.

### 3.2. Tính mới về mặt kỹ thuật

Về mặt kỹ thuật, đề tài đóng góp ba cải tiến chính. Thứ nhất, module PSSM-A triển khai cơ chế phân đoạn chồng lấp (overlapping segmentation) với tỉ lệ chồng lấp có thể điều chỉnh (mặc định 40%), cho phép mỗi instance SSM xử lý một vùng không gian cục bộ trong khi vẫn duy trì tính liên tục thông tin tại các biên phân đoạn. Số lượng phân đoạn được thiết kế tăng tiến theo chiều sâu mạng (progressive segments), phù hợp với đặc tính đa tỉ lệ của bản đồ đặc trưng tại các tầng khác nhau. Thứ hai, cơ chế tổng hợp liên phân đoạn (Cross-Segment Attention Aggregation) sử dụng multi-head attention để học trọng số tổng hợp một cách thích ứng theo nội dung, thay vì đơn thuần lấy trung bình hoặc nối (concatenation) như các phương pháp thông thường. Module này kết hợp cả đặc trưng từ nhánh SSM và nhánh tích chập thông qua projection fusion, tạo nên biểu diễn đặc trưng phong phú hơn. Thứ ba, khối Gated CNN được tích hợp cơ chế layer scaling với giá trị khởi tạo nhỏ (1e-6) và hỗ trợ positional embedding tùy chọn, giúp ổn định quá trình huấn luyện và cải thiện khả năng hội tụ trên tập dữ liệu y tế có kích thước hạn chế.

### 3.3. Tính mới về mặt ứng dụng

Về phương diện ứng dụng, đây là một trong những nghiên cứu đầu tiên áp dụng State Space Model theo hướng đa phân đoạn song song vào bài toán phân loại ảnh X-quang phổi. Các nghiên cứu trước đó về SSM trong y tế chủ yếu tập trung vào phân đoạn ảnh (image segmentation) hoặc xử lý chuỗi thời gian; việc ứng dụng SSM kết hợp Gated CNN cho bài toán phân loại ảnh y tế, đặc biệt trên ảnh X-quang phổi, vẫn còn rất hạn chế trong tài liệu. Mô hình đề xuất được thiết kế với khả năng mở rộng linh hoạt: hỗ trợ bốn chế độ kiến trúc (three-way parallel, two-way PSSM-Gated, two-way Conv-Gated, và sequential), cho phép điều chỉnh phù hợp với từng bài toán cụ thể và điều kiện tài nguyên tính toán thực tế.

---

## 4. Kết quả nghiên cứu

### 4.1. Kiến trúc đề xuất

Mô hình PVMedMambaCNN được xây dựng theo kiến trúc phân tầng (hierarchical) bốn giai đoạn, tương tự cách tổ chức của các mô hình thị giác máy tính hiện đại. Ảnh đầu vào kích thước 224×224×3 được chia thành các patch thông qua module PatchEmbed2D với kích thước patch 4×4, tạo ra bản đồ đặc trưng ban đầu có số kênh 96. Qua bốn giai đoạn xử lý, số kênh đặc trưng tăng dần theo cấp số nhân [96, 192, 384, 768], trong khi kích thước không gian giảm dần nhờ các lớp PatchMerging2D. Số khối xử lý tại mỗi giai đoạn lần lượt là [2, 2, 4, 2], với giai đoạn thứ ba (384 kênh) được thiết kế sâu nhất nhằm tập trung năng lực mô hình hóa tại mức biểu diễn trung gian.

Tại mỗi giai đoạn, mỗi khối HybridBlock thực hiện xử lý song song ba nhánh. Nhánh thứ nhất (Conv branch) áp dụng chuỗi tích chập 3×3 và 1×1 với GroupNorm và kích hoạt ReLU để trích xuất đặc trưng cục bộ. Nhánh thứ hai (PSSM-A branch) chia bản đồ đặc trưng thành các phân đoạn chồng lấp (mặc định 4 phân đoạn, tỉ lệ chồng lấp 40%), xử lý qua các instance SegmentSSM sử dụng phép quét chọn lọc (selective scan) và tích chập 2D cục bộ, sau đó tổng hợp kết quả bằng cơ chế attention liên phân đoạn. Nhánh thứ ba (Gated CNN branch) sử dụng tích chập depthwise kernel 7×7 cho trộn không gian (spatial mixing), tiếp theo là trộn kênh (channel mixing) và mạng truyền thẳng (FFN) với cơ chế cổng SiLU. Kết quả ba nhánh được nối và xáo trộn kênh để tạo đầu ra khối. Đặc trưng cuối cùng tại giai đoạn bốn (768 kênh) được gộp toàn cục (adaptive average pooling) và đưa qua lớp phân loại tuyến tính.

### 4.2. Quá trình thực nghiệm

Quá trình thực nghiệm được tiến hành trên tập dữ liệu ảnh X-quang phổi, bao gồm cả cấu hình phân loại nhị phân (binary classification) và đa lớp (multi-class classification). Bộ dữ liệu được chia thành tập huấn luyện, tập kiểm định, và tập kiểm tra theo tỉ lệ chuẩn, đảm bảo không có sự chồng lấp giữa các tập. Các kỹ thuật tăng cường dữ liệu (data augmentation) được áp dụng bao gồm MixUp, CutMix, và lấy mẫu cân bằng (balanced sampling) nhằm giải quyết vấn đề mất cân bằng lớp — vốn phổ biến trong dữ liệu y tế.

Chiến lược huấn luyện được thiết kế tỉ mỉ với các thành phần chính: hàm mất mát kết hợp Focal Loss (giảm ảnh hưởng của mẫu dễ phân loại) và AUC Margin Loss (tối ưu trực tiếp chỉ số AUC); bộ tối ưu AdamW với lịch trình giảm tốc độ học dạng cosine annealing; cơ chế Exponential Moving Average (EMA) để ổn định trọng số mô hình; và gradient clipping để ngăn ngừa gradient bùng nổ. Kỹ thuật Test-Time Augmentation (TTA) và Stochastic Weight Averaging (SWA) cũng được tích hợp nhằm cải thiện năng lực tổng quát hóa của mô hình trong giai đoạn kiểm tra. Quá trình fine-tuning được thực hiện với chiến lược đóng băng backbone (freezing backbone layers) trong giai đoạn đầu, sau đó mở dần (gradual unfreezing) để tinh chỉnh toàn bộ mô hình.

### 4.3. Kết quả đạt được

Kết quả thực nghiệm cho thấy mô hình PVMedMambaCNN đạt chỉ số AUC vượt trội so với các phương pháp baseline trên tập dữ liệu ảnh X-quang phổi. Cụ thể, mô hình đạt AUC trên 0,99 trên tập dữ liệu phân loại đa lớp, thể hiện khả năng phân biệt chính xác giữa các lớp bệnh lý. So với các mô hình CNN truyền thống (ResNet, VGG) và các mô hình pretrained phổ biến (EfficientNet), mô hình đề xuất cho thấy sự cải thiện đáng kể về AUC, đặc biệt trong các trường hợp tổn thương lan tỏa hoặc có kích thước nhỏ, nơi khả năng mô hình hóa phụ thuộc tầm xa của nhánh PSSM-A phát huy lợi thế rõ rệt.

Các thí nghiệm ablation study xác nhận vai trò bổ trợ của từng nhánh trong kiến trúc. Kiến trúc ba nhánh song song (three-way) cho kết quả tốt nhất khi so sánh với các biến thể hai nhánh hoặc tuần tự, chứng tỏ sự kết hợp đồng thời ba cơ chế trích xuất đặc trưng mang lại tính bổ sung (complementarity) cao. Nhánh PSSM-A đóng góp lớn nhất vào việc cải thiện AUC, trong khi nhánh Gated CNN giúp ổn định quá trình huấn luyện và tăng tốc hội tụ. Cơ chế tổng hợp liên phân đoạn dựa trên attention cho kết quả vượt trội so với phương pháp tổng hợp trung bình đơn giản, khẳng định tầm quan trọng của việc tổng hợp thích ứng theo nội dung.

Về hiệu năng tính toán, mô hình có khoảng 53 triệu tham số ở biến thể Tiny, thời gian huấn luyện mỗi epoch nằm trong phạm vi cho phép trên phần cứng phổ thông. Phép quét chọn lọc được tối ưu bằng JIT compilation giúp cải thiện tốc độ suy luận so với triển khai tham chiếu gốc.

---

## 5. Đóng góp về mặt kinh tế – xã hội, giáo dục và đào tạo, an ninh, quốc phòng và khả năng áp dụng của đề tài

### 5.1. Đóng góp về mặt kinh tế – xã hội

Kết quả nghiên cứu của đề tài có tiềm năng ứng dụng trực tiếp trong thực tiễn y tế, đặc biệt tại các cơ sở khám chữa bệnh nơi nhu cầu sàng lọc ảnh X-quang phổi rất lớn nhưng nguồn nhân lực bác sĩ chẩn đoán hình ảnh còn hạn chế. Mô hình PVMedMambaCNN có thể được tích hợp vào hệ thống hỗ trợ chẩn đoán (Computer-Aided Diagnosis – CAD) tại các bệnh viện, đóng vai trò công cụ sàng lọc tự động, hỗ trợ bác sĩ phát hiện sớm các bệnh lý phổi như viêm phổi, tràn dịch màng phổi, hoặc các tổn thương nghi ngờ ác tính. Việc tự động hóa quy trình sàng lọc ban đầu giúp giảm tải khối lượng công việc cho đội ngũ y tế, rút ngắn thời gian chờ đợi kết quả cho bệnh nhân, và tiết kiệm chi phí vận hành cho cơ sở y tế. Đặc biệt, tại các vùng nông thôn, miền núi, nơi thiếu bác sĩ chuyên khoa chẩn đoán hình ảnh, một hệ thống CAD dựa trên mô hình đề xuất có thể góp phần thu hẹp khoảng cách tiếp cận dịch vụ y tế chất lượng giữa các vùng miền.

Khả năng mở rộng của mô hình sang các bài toán y tế khác cũng là một đóng góp đáng chú ý. Kiến trúc PVMedMambaCNN được thiết kế theo hướng tổng quát, không phụ thuộc vào đặc thù của riêng ảnh X-quang phổi. Do đó, mô hình hoàn toàn có thể được điều chỉnh và áp dụng cho các bài toán phân loại ảnh y tế khác như phân loại ảnh siêu âm vú (breast ultrasound classification), phân loại tổn thương da (dermoscopy image classification), hoặc phân loại ảnh mô bệnh học (histopathology image classification). Tính linh hoạt trong kiến trúc — với bốn chế độ vận hành có thể lựa chọn — cho phép tùy chỉnh mô hình phù hợp với đặc thù của từng loại dữ liệu y tế và điều kiện tài nguyên tính toán tại mỗi cơ sở.

### 5.2. Đóng góp về mặt giáo dục và đào tạo

Về phương diện giáo dục và đào tạo, đề tài mang lại giá trị nghiên cứu học thuật quan trọng. Toàn bộ mã nguồn, quy trình thực nghiệm, và kết quả phân tích được tổ chức có hệ thống, có thể phục vụ làm tài liệu tham khảo cho sinh viên và học viên cao học trong các ngành Khoa học Máy tính, Trí tuệ nhân tạo, và Kỹ thuật Y sinh. Nghiên cứu cung cấp một trường hợp điển hình (case study) về phương pháp tiếp cận thiết kế kiến trúc mạng nơ-ron sâu cho bài toán y tế, bao gồm quy trình từ phân tích bài toán, thiết kế kiến trúc, triển khai thực nghiệm, đến đánh giá và so sánh kết quả. Đây là nguồn tư liệu hữu ích cho việc giảng dạy các môn học liên quan đến học sâu ứng dụng trong y tế tại bậc đại học và sau đại học.

Ngoài ra, đề tài góp phần đào tạo năng lực nghiên cứu khoa học cho nhóm thực hiện, bao gồm kỹ năng tổng quan tài liệu, thiết kế thực nghiệm, phân tích dữ liệu, và viết báo cáo khoa học. Các sản phẩm học thuật tiềm năng từ đề tài — bao gồm bài báo khoa học công bố tại hội nghị hoặc tạp chí chuyên ngành — sẽ đóng góp vào uy tín học thuật của nhà trường và khẳng định năng lực nghiên cứu của đơn vị.

### 5.3. Khả năng áp dụng của đề tài

Mô hình đề xuất đã được thiết kế với sự cân nhắc về khả năng triển khai thực tế. Với kích thước tham số ở mức hợp lý (~53 triệu tham số cho biến thể Tiny), mô hình có thể vận hành trên các máy trạm với GPU tầm trung — phù hợp với điều kiện hạ tầng CNTT hiện tại tại các bệnh viện tuyến tỉnh và tuyến trung ương. Việc hỗ trợ suy luận CPU (thông qua triển khai selective scan tham chiếu được tối ưu JIT) đảm bảo mô hình vẫn hoạt động được trên phần cứng không có GPU chuyên dụng, tuy tốc độ có giảm. Trong tương lai, mô hình có thể được tối ưu thêm bằng các kỹ thuật nén mô hình (model pruning, knowledge distillation, quantization) để phù hợp với triển khai trên thiết bị biên (edge devices), mở ra khả năng ứng dụng tại các trạm y tế cơ sở hoặc tích hợp vào các thiết bị X-quang kỹ thuật số di động.

---

---

## Chương 1: Tổng quan

### 1.1 Đặt vấn đề

Trong những năm gần đây, sự phát triển vượt bậc của trí tuệ nhân tạo (Artificial Intelligence — AI) và học sâu (deep learning) đã mở ra những hướng đi mới đầy triển vọng trong lĩnh vực y tế, đặc biệt là phân tích và chẩn đoán hình ảnh y khoa. Ảnh X-quang phổi (chest X-ray) là một trong những phương tiện chẩn đoán hình ảnh phổ biến nhất trên thế giới, được sử dụng rộng rãi trong sàng lọc và phát hiện các bệnh lý hô hấp như viêm phổi, lao phổi, tràn dịch màng phổi, và các tổn thương nghi ngờ ác tính. Theo thống kê của Tổ chức Y tế Thế giới (WHO), các bệnh lý đường hô hấp dưới là một trong những nguyên nhân gây tử vong hàng đầu toàn cầu, trong đó việc phát hiện sớm thông qua ảnh X-quang đóng vai trò then chốt trong cải thiện tiên lượng điều trị.

Tuy nhiên, việc đọc và phân tích ảnh X-quang phổi đòi hỏi chuyên gia chẩn đoán hình ảnh có kinh nghiệm, trong khi nguồn nhân lực này còn thiếu hụt nghiêm trọng tại nhiều quốc gia đang phát triển, bao gồm Việt Nam. Tại các bệnh viện tuyến huyện và trạm y tế cơ sở, nơi thiếu bác sĩ chuyên khoa, việc chẩn đoán sai hoặc bỏ sót tổn thương trên ảnh X-quang là tình trạng không hiếm gặp. Bối cảnh này đặt ra nhu cầu cấp thiết về việc xây dựng các hệ thống hỗ trợ chẩn đoán tự động bằng máy tính (Computer-Aided Diagnosis — CAD), trong đó mô hình phân loại ảnh X-quang phổi dựa trên học sâu là thành phần cốt lõi.

Về mặt kỹ thuật, các phương pháp phân loại ảnh y tế hiện nay dựa chủ yếu trên ba hướng tiếp cận chính, mỗi hướng đều tồn tại những hạn chế nhất định. Thứ nhất, mạng nơ-ron tích chập (CNN) — bao gồm các kiến trúc tiêu biểu như ResNet, VGG, EfficientNet — đã chứng minh hiệu quả cao trong trích xuất đặc trưng cục bộ, nhưng gặp khó khăn trong việc mô hình hóa các phụ thuộc tầm xa (long-range dependencies) do trường tiếp nhận (receptive field) bị giới hạn bởi kích thước kernel. Hạn chế này đặc biệt nghiêm trọng khi phân tích ảnh X-quang phổi, nơi các tổn thương có thể lan tỏa trên diện rộng hoặc có mối liên hệ giữa các vùng giải phẫu nằm xa nhau. Thứ hai, mô hình Transformer với cơ chế self-attention có khả năng nắm bắt quan hệ toàn cục giữa mọi vị trí trong ảnh, tuy nhiên độ phức tạp tính toán bậc hai O(L²) theo số lượng token khiến Transformer không phù hợp với triển khai thực tế trên phần cứng hạn chế tại các cơ sở y tế. Thứ ba, State Space Model (SSM) và kiến trúc Mamba mới đây đã cho thấy khả năng mô hình hóa chuỗi dài với độ phức tạp tuyến tính O(L), nhưng khi áp dụng cho ảnh 2D, các mô hình SSM hiện tại chủ yếu xử lý toàn bộ ảnh như một chuỗi 1D duy nhất, chưa khai thác hiệu quả cấu trúc không gian hai chiều vốn có của ảnh y tế.

Khoảng trống nghiên cứu rõ ràng nhất nằm ở chỗ: chưa có công trình nào kết hợp đồng thời ba cơ chế — tích chập đa tỉ lệ, State Space Model đa phân đoạn song song, và Gated CNN — trong cùng một kiến trúc thống nhất cho bài toán phân loại ảnh y tế. Các nghiên cứu hiện có hoặc sử dụng đơn lẻ một trong ba cơ chế, hoặc kết hợp tối đa hai cơ chế theo kiểu tuần tự, chưa khai thác được tính bổ sung (complementarity) giữa ba dạng trích xuất đặc trưng khác nhau.

Xuất phát từ những phân tích trên, đề tài "Phát triển mô hình State Space đa phân đoạn kết hợp Gated CNN cho phân loại ảnh y tế" được thực hiện nhằm xây dựng một kiến trúc lai mới, tận dụng đồng thời ưu điểm của CNN (trích xuất đặc trưng cục bộ), SSM (mô hình hóa phụ thuộc tầm xa), và cơ chế cổng (kiểm soát luồng thông tin tinh vi), hướng đến mục tiêu nâng cao hiệu năng phân loại ảnh X-quang phổi với chi phí tính toán hợp lý.

### 1.2 Mục tiêu nghiên cứu

#### 1.2.1 Mục tiêu tổng quát

Nghiên cứu và phát triển một kiến trúc mạng nơ-ron sâu lai (hybrid deep neural network) kết hợp State Space Model đa phân đoạn song song với cơ chế Gated CNN, nhằm nâng cao hiệu năng phân loại ảnh X-quang phổi so với các phương pháp hiện có, đồng thời đảm bảo khả năng triển khai thực tế trên phần cứng phổ thông.

#### 1.2.2 Mục tiêu cụ thể

Các mục tiêu cụ thể của đề tài bao gồm:

1. **Thiết kế kiến trúc PVMedMambaCNN**: Xây dựng mô hình lai ba nhánh song song (three-way hybrid) tích hợp nhánh tích chập đa tỉ lệ (multi-scale convolution), nhánh Parallel SSM with Aggregation (PSSM-A), và nhánh Gated CNN trong cùng một khối xử lý (HybridBlock), với cấu trúc phân tầng bốn giai đoạn [96, 192, 384, 768] kênh.

2. **Phát triển module PSSM-A**: Thiết kế cơ chế phân chia ảnh thành nhiều phân đoạn chồng lấp (overlapping segments), xử lý song song bằng các instance SSM độc lập, và tổng hợp kết quả bằng cơ chế Cross-Segment Attention Aggregation, nhằm khai thác hiệu quả cấu trúc không gian 2D của ảnh y tế.

3. **Đạt chỉ số AUC ≥ 0,99** trên tập dữ liệu ảnh X-quang phổi chuẩn, với thời gian huấn luyện không vượt quá 90 phút mỗi epoch trên cấu hình phần cứng phổ thông (1 GPU 16 GB VRAM).

4. **Thực hiện đánh giá so sánh có hệ thống** giữa mô hình đề xuất với các mô hình baseline (ResNet, EfficientNet, MedMamba) và các biến thể kiến trúc (two-way, sequential) trên cùng điều kiện thực nghiệm, sử dụng các độ đo chuẩn (AUC, Accuracy, F1-score).

5. **Thực hiện ablation study** để phân tích định lượng đóng góp của từng thành phần kiến trúc (Conv branch, PSSM-A branch, Gated CNN branch, cơ chế tổng hợp liên phân đoạn) đối với hiệu năng tổng thể, nhằm chứng minh tính cần thiết và hiệu quả của từng module đề xuất.

### 1.3 Đối tượng và phạm vi nghiên cứu

#### 1.3.1 Đối tượng nghiên cứu

Đối tượng nghiên cứu của đề tài bao gồm:

- Các kiến trúc mạng nơ-ron sâu cho bài toán phân loại ảnh, bao gồm mạng tích chập (CNN), State Space Model (SSM/Mamba), và cơ chế cổng (Gated Neural Networks).
- Phương pháp biểu diễn đa phân đoạn (multi-segment representation) trong xử lý ảnh 2D bằng mô hình chuỗi.
- Các kỹ thuật huấn luyện nâng cao cho dữ liệu y tế: tăng cường dữ liệu (MixUp, CutMix), hàm mất mát chuyên biệt (Focal Loss), và chiến lược tối ưu (EMA, SWA).
- Tập dữ liệu ảnh X-quang phổi dùng cho đánh giá hiệu năng mô hình.

#### 1.3.2 Phạm vi nghiên cứu

Phạm vi nghiên cứu của đề tài được giới hạn trong các khía cạnh sau:

- **Về dữ liệu**: Sử dụng tập dữ liệu ảnh X-quang phổi công khai, bao gồm cấu hình phân loại nhị phân (binary classification) và đa lớp (multi-class classification). Ngoài ra, mô hình cũng được đánh giá trên tập dữ liệu BreastMNIST để kiểm chứng khả năng tổng quát hóa sang các dạng ảnh y tế khác.
- **Về mô hình**: Tập trung vào kiến trúc PVMedMambaCNN đề xuất và các biến thể (three-way, two-way, sequential). Không bao gồm việc huấn luyện từ đầu (from scratch) các mô hình pretrained lớn mà chỉ sử dụng chúng làm baseline để so sánh.
- **Về phần cứng**: Thực nghiệm được tiến hành trên cấu hình 1 GPU (NVIDIA với 16 GB VRAM), phản ánh điều kiện phần cứng phổ thông tại các cơ sở giáo dục và y tế.
- **Về đánh giá**: Sử dụng AUC-ROC làm độ đo chính, kết hợp Accuracy và F1-score làm độ đo bổ sung. Không đánh giá hiệu năng triển khai trên thiết bị biên (edge deployment) hoặc tích hợp vào hệ thống lâm sàng thực tế.

### 1.4 Phương pháp nghiên cứu

Đề tài sử dụng kết hợp các phương pháp nghiên cứu sau:

**Phương pháp nghiên cứu lý thuyết**: Tổng quan và phân tích có hệ thống các công trình nghiên cứu liên quan trong ba lĩnh vực: CNN cho phân loại ảnh y tế, State Space Model cho thị giác máy tính, và cơ chế cổng trong mạng nơ-ron sâu. Từ đó, xác định khoảng trống nghiên cứu, xây dựng giả thuyết khoa học, và đề xuất hướng tiếp cận mới. Cơ sở toán học của SSM (hệ phương trình trạng thái, rời rạc hóa ZOH, selective scan) và cơ chế cổng (GLU, SiLU-Gating) được phân tích để làm nền tảng cho thiết kế kiến trúc.

**Phương pháp thiết kế và triển khai**: Kiến trúc PVMedMambaCNN được thiết kế theo nguyên tắc module hóa (modular design), trong đó mỗi thành phần (Conv branch, PSSM-A branch, Gated CNN branch, module tổng hợp) được xây dựng và kiểm thử độc lập trước khi tích hợp. Mô hình được triển khai bằng framework PyTorch, sử dụng các thư viện hỗ trợ bao gồm timm (cho các module cơ bản), einops (cho phép biến đổi tensor), và mamba-ssm (cho phép quét chọn lọc tối ưu trên GPU).

**Phương pháp thực nghiệm**: Thực nghiệm được tổ chức theo quy trình chuẩn trong nghiên cứu học máy: chia dữ liệu (train/validation/test split), huấn luyện với các siêu tham số đã tối ưu, đánh giá trên tập kiểm tra chưa từng thấy. Ablation study được thực hiện bằng cách lần lượt loại bỏ hoặc thay thế từng thành phần kiến trúc để đo lường đóng góp biên (marginal contribution). So sánh với baseline sử dụng cùng bộ dữ liệu, cùng chiến lược tiền xử lý, và cùng phương pháp đánh giá để đảm bảo tính công bằng.

**Phương pháp phân tích và đánh giá**: Kết quả được đánh giá bằng các độ đo chuẩn quốc tế (AUC-ROC, Accuracy, F1-score) và phân tích thống kê. Đường cong ROC được vẽ để trực quan hóa hiệu năng phân loại. Số lượng tham số (parameters) và thời gian huấn luyện được báo cáo để đánh giá hiệu quả tính toán.

### 1.5 Ý nghĩa khoa học và thực tiễn

#### 1.5.1 Ý nghĩa khoa học

Về mặt khoa học, đề tài đóng góp vào lĩnh vực nghiên cứu kiến trúc mạng nơ-ron sâu theo ba hướng chính. Thứ nhất, đề tài đề xuất một kiến trúc lai ba nhánh song song (three-way parallel hybrid) chưa từng được công bố, chứng minh tính khả thi và hiệu quả của việc kết hợp đồng thời CNN, SSM, và cơ chế cổng trong cùng một khối tính toán cho bài toán phân loại ảnh y tế. Thứ hai, module PSSM-A với cơ chế phân đoạn chồng lấp và tổng hợp liên phân đoạn bằng attention đề xuất một phương pháp mới để áp dụng SSM vào dữ liệu ảnh 2D, khắc phục hạn chế của cách tiếp cận trải phẳng toàn bộ ảnh thành chuỗi 1D. Thứ ba, các kết quả ablation study cung cấp hiểu biết sâu sắc về vai trò bổ sung của từng cơ chế trích xuất đặc trưng, đóng góp vào cơ sở lý luận cho việc thiết kế kiến trúc lai trong tương lai.

Kết quả nghiên cứu có tiềm năng công bố tại các hội nghị và tạp chí khoa học chuyên ngành về trí tuệ nhân tạo và xử lý ảnh y tế, đóng góp vào kho tri thức chung của cộng đồng học thuật.

#### 1.5.2 Ý nghĩa thực tiễn

Về mặt thực tiễn, mô hình PVMedMambaCNN có khả năng được tích hợp vào các hệ thống hỗ trợ chẩn đoán (CAD) tại bệnh viện, hỗ trợ bác sĩ trong quy trình sàng lọc ảnh X-quang phổi. Với chỉ số AUC đạt trên 0,99, mô hình đề xuất có độ chính xác đủ cao để phục vụ như bước sàng lọc tự động ban đầu, giúp giảm tải khối lượng công việc cho đội ngũ chẩn đoán hình ảnh. Kiến trúc được thiết kế cho phần cứng phổ thông (1 GPU 16 GB), phù hợp với điều kiện hạ tầng tại đa số cơ sở y tế trong nước. Ngoài ra, tính linh hoạt với bốn chế độ kiến trúc (three-way, two-way PSSM-Gated, two-way Conv-Gated, sequential) cho phép điều chỉnh mô hình phù hợp với từng bài toán y tế cụ thể và điều kiện tài nguyên tính toán thực tế.


---

## Chương 2: Cơ sở lý thuyết

### 2.1 Tổng quan về phân loại ảnh y tế

Phân loại ảnh y tế (medical image classification) là bài toán gán một hoặc nhiều nhãn bệnh lý cho ảnh đầu vào, trong đó mỗi nhãn tương ứng với một trạng thái lâm sàng cụ thể. Cho tập dữ liệu huấn luyện D = {(x_i, y_i)}_{i=1}^{N} với x_i ∈ ℝ^{H×W×C} là ảnh y tế và y_i ∈ {1, 2, ..., K} là nhãn lớp, bài toán đặt ra là tìm ánh xạ f_θ: ℝ^{H×W×C} → ℝ^K sao cho hàm mất mát trên tập kiểm tra được tối thiểu hóa.

Ảnh X-quang phổi là một trong những dạng dữ liệu y tế phổ biến nhất, được sử dụng rộng rãi trong sàng lọc và chẩn đoán các bệnh lý hô hấp. Dữ liệu ảnh y tế nói chung mang một số đặc thù ảnh hưởng trực tiếp đến thiết kế mô hình: (i) mất cân bằng lớp nghiêm trọng — số lượng mẫu bình thường thường vượt trội so với mẫu bệnh lý; (ii) kích thước tập dữ liệu hạn chế do chi phí thu thập và gán nhãn bởi chuyên gia; (iii) yêu cầu độ nhạy (sensitivity) cao vì bỏ sót bệnh lý có hậu quả nghiêm trọng hơn so với cảnh báo sai; (iv) các tổn thương có thể lan tỏa trên diện rộng hoặc rất nhỏ, đòi hỏi mô hình phải nắm bắt được cả đặc trưng cục bộ lẫn quan hệ tầm xa giữa các vùng ảnh.

### 2.2 Mạng nơ-ron tích chập (Convolutional Neural Network)

#### 2.2.1 Phép tích chập

Mạng nơ-ron tích chập (CNN) là kiến trúc nền tảng trong xử lý ảnh, hoạt động dựa trên phép tích chập rời rạc hai chiều. Cho ảnh đầu vào X ∈ ℝ^{H×W×C_in} và bộ lọc (kernel) W ∈ ℝ^{k×k×C_in×C_out}, phép tích chập được định nghĩa:

$$Y(i, j, c_{out}) = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} \sum_{c=0}^{C_{in}-1} X(i+m, j+n, c) \cdot W(m, n, c, c_{out}) + b(c_{out})$$

trong đó Y ∈ ℝ^{H'×W'×C_out} là bản đồ đặc trưng đầu ra, b là hệ số bias, và kích thước đầu ra phụ thuộc vào stride (s) và padding (p): H' = (H - k + 2p)/s + 1.

Trường tiếp nhận (receptive field) của CNN tại tầng thứ l được tính theo công thức đệ quy:

$$r_l = r_{l-1} + (k_l - 1) \times \prod_{i=1}^{l-1} s_i$$

với r_0 = 1, k_l là kích thước kernel, s_i là stride tại tầng thứ i. Hạn chế chính của CNN truyền thống là trường tiếp nhận tăng tuyến tính theo số tầng, gây khó khăn trong việc nắm bắt phụ thuộc tầm xa.

#### 2.2.2 Tích chập depthwise separable

Tích chập depthwise separable (Howard et al., 2017) phân tách phép tích chập tiêu chuẩn thành hai bước:

**Depthwise convolution**: Áp dụng riêng lẻ một bộ lọc k×k cho từng kênh đầu vào:

$$Y_{dw}(i, j, c) = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} X(i+m, j+n, c) \cdot W_{dw}(m, n, c)$$

**Pointwise convolution**: Kết hợp thông tin liên kênh bằng tích chập 1×1:

$$Y_{pw}(i, j, c_{out}) = \sum_{c=0}^{C_{in}-1} Y_{dw}(i, j, c) \cdot W_{pw}(c, c_{out})$$

Chi phí tính toán giảm từ O(k²·C_in·C_out·H·W) xuống O(k²·C_in·H·W + C_in·C_out·H·W), tức giảm khoảng 1/C_out + 1/k² lần so với tích chập tiêu chuẩn.


### 2.3 Xử lý ảnh số và tiền xử lý dữ liệu

#### 2.3.1 Biểu diễn ảnh số

*(Nội dung sẽ được bổ sung)*

#### 2.3.2 Các phép biến đổi ảnh trong tiền xử lý

*(Nội dung sẽ được bổ sung)*

#### 2.3.3 Tăng cường dữ liệu ảnh y tế (MixUp, CutMix)

*(Nội dung sẽ được bổ sung)*

### 2.4 State Space Model (SSM)

#### 2.4.1 Hệ phương trình trạng thái liên tục

State Space Model là lớp mô hình chuỗi dựa trên hệ phương trình vi phân tuyến tính bất biến theo thời gian (Linear Time-Invariant — LTI). Hệ phương trình trạng thái liên tục được mô tả bởi:

$$h'(t) = \mathbf{A} \cdot h(t) + \mathbf{B} \cdot x(t)$$

$$y(t) = \mathbf{C} \cdot h(t) + \mathbf{D} \cdot x(t)$$

trong đó x(t) ∈ ℝ là tín hiệu đầu vào, y(t) ∈ ℝ là tín hiệu đầu ra, h(t) ∈ ℝ^N là vector trạng thái ẩn (hidden state) với N là chiều của không gian trạng thái, A ∈ ℝ^{N×N} là ma trận chuyển trạng thái (state transition matrix), B ∈ ℝ^{N×1} là ma trận đầu vào (input matrix), C ∈ ℝ^{1×N} là ma trận đầu ra (output matrix), và D ∈ ℝ là hệ số kết nối trực tiếp (skip connection).

#### 2.4.2 Rời rạc hóa (Discretization)

Để xử lý tín hiệu rời rạc, hệ liên tục được rời rạc hóa bằng phương pháp Zero-Order Hold (ZOH) với bước thời gian Δ > 0:

$$\bar{\mathbf{A}} = \exp(\Delta \cdot \mathbf{A})$$

$$\bar{\mathbf{B}} = (\Delta \cdot \mathbf{A})^{-1} \cdot (\exp(\Delta \cdot \mathbf{A}) - \mathbf{I}) \cdot \Delta \cdot \mathbf{B} \approx \Delta \cdot \mathbf{B}$$

Hệ phương trình rời rạc tương ứng:

$$h_t = \bar{\mathbf{A}} \cdot h_{t-1} + \bar{\mathbf{B}} \cdot x_t$$

$$y_t = \mathbf{C} \cdot h_t + \mathbf{D} \cdot x_t$$

Phép tính đệ quy trên có thể được triển khai dưới dạng quét song song (parallel scan) với độ phức tạp O(L log L), hoặc dạng tích chập toàn cục y = K * x với kernel K = (C·B̄, C·Ā·B̄, C·Ā²·B̄, ...) khi các tham số không phụ thuộc đầu vào.

#### 2.4.3 Mamba — SSM có cơ chế chọn lọc

Kiến trúc Mamba (Gu và Dao, 2023) đưa ra cải tiến quan trọng so với SSM tuyến tính bất biến: các ma trận B, C và bước thời gian Δ được tính phụ thuộc vào đầu vào (input-dependent), cho phép mô hình chọn lọc thông tin theo ngữ cảnh:

$$\mathbf{B}_t = \text{Linear}_B(x_t), \quad \mathbf{C}_t = \text{Linear}_C(x_t), \quad \Delta_t = \text{softplus}(\text{Linear}_\Delta(x_t))$$

Ma trận A được tham số hóa dưới dạng logarit để đảm bảo tính ổn định: A = -exp(A_log) với A_log là tham số học được, đảm bảo các giá trị riêng của A luôn âm (hệ ổn định).

Phép quét chọn lọc (selective scan) được triển khai hiệu quả trên GPU thông qua thuật toán kernel fusion:

```
Với mỗi bước t = 1, 2, ..., L:
    Ā_t = exp(Δ_t · A)           // Rời rạc hóa A phụ thuộc đầu vào
    B̄_t = Δ_t · B_t              // Rời rạc hóa B phụ thuộc đầu vào
    h_t = Ā_t ⊙ h_{t-1} + B̄_t ⊙ x_t   // Cập nhật trạng thái
    y_t = C_t · h_t + D · x_t          // Tính đầu ra
```

Độ phức tạp tính toán của Mamba là O(L) theo chiều dài chuỗi, so với O(L²) của cơ chế self-attention trong Transformer, mang lại lợi thế đáng kể khi xử lý chuỗi dài.

#### 2.4.4 Mamba cho thị giác máy tính
Mặc dù Mamba ban đầu được thiết kế cho dữ liệu chuỗi một chiều, việc mở rộng sang dữ liệu ảnh hai chiều đặt ra thách thức cơ bản: dữ liệu ảnh có bản chất không gian và phi chuỗi, trong khi SSM vận hành trên chuỗi tuần tự một chiều. Các công trình gần đây đề xuất nhiều chiến lược quét (scanning strategy) khác nhau để vượt qua hạn chế này.

Chiến lược quét đa chiều. VMamba [Liu et al., 2024] đề xuất cơ chế Cross-Scan, trong đó ảnh được quét theo bốn hướng độc lập (hai chiều ngang và dọc, cả xuôi lẫn ngược), sau đó tổng hợp kết quả. Vision Mamba (Vim) [Zhu et al., 2024] áp dụng SSM hai chiều kết hợp với quét hai hướng. LocalMamba [Huang et al., 2024] đề xuất chia ảnh thành các cửa sổ cục bộ và áp dụng quét riêng biệt trong từng cửa sổ. MedMamba [Yue et al., 2024] tích hợp nhánh tích chập đa tỷ lệ song song với nhánh SSM để khai thác đồng thời đặc trưng cục bộ và phụ thuộc tầm xa trong ảnh y tế.

Mô-đun SegmentSSM. SegmentSSM là đơn vị xử lý SSM cơ bản cho từng vùng không gian. Mỗi SegmentSSM nhận đầu vào là chuỗi token x\ \in\ \operatorname{R}^{B\times L_s\times D_{inner}} của một vùng có kích thước H_s\ \times\ L_s(L_s\ =\ H_s\ \times\ W_s\ ), thực hiện tích chập cục bộ 2D cấp vùng (phương trình 2.22), rồi áp dụng SSM chọn lọc theo phương trình (2.10)–(2.14). Trong PSSM_A, SegmentSSM được gọi với expand=1 và d_{model}\ =\ D_{inner_PSSM_A} , do đó D_{inner} của SegmentSSM = 1\ \times\ D_{inner_PSSM_A} = 2 × Dmodel gốc .

Mô-đun MultiScaleSegmentSSM (cải tiến). Phiên bản cải tiến thay thế lớp tích chập đơn trong SegmentSSM bằng ba nhánh tích chập theo chiều sâu song song. Mô-đun được khởi tạo với {d_{model}\ =\ D}_{inner_PSSM_A}  và expand=1. Do đó, self.d_inner = int(1 × D_{inner_PSSM_A}) = D_{inner_PSSM_A}. Ba nhánh tích chập với kích thước nhân 3×3, 5×5 và 7×7 đều vận hành trên không gian D_inner này:
f_k\ =\ {DW}_{{Conv}_{k\times k}}(x_{2D})\ ,\ \ \ \ k\ \in\ {3,\ 5,\ 7}	(2.24)

Trọng số tổng hợp giữa ba tỷ lệ được xác định bởi cơ chế chú ý tỷ lệ thích nghi (adaptive scale attention). Quá trình gồm 4 bước tuần tự: GAP giảm không gian về 1×1, {Conv}_{1\times1} giảm kênh từ {3D}_{inner} xuống D_{inner} /4 (không có giới hạn tối thiểu, khác với ECAModule hay SEModule), ReLU kích hoạt phi tuyến, {Conv}_{1\times1} ánh xạ về 3 kênh tương ứng 3 tỷ lệ, và Softmax chuẩn hóa:
s\ =\ GAP([f_3;\ f_5;\ f_7]) →  h= Conv1×1(s)  →  h' = ReLU(h)
	(2.25)
w\ =\ Softmax({Conv}_{1\times1}(h\prime))\ \ \in\ \operatorname{R}^3
	(2.26)
f_{ms\ }=\ w_1f_3\ +\ w_2f_5\ +\ w_3f_7
	(2.27)

Sau đó f_{ms\ } được chuẩn hóa bởi GroupNorm và kích hoạt SiLU trước khi đưa vào SSM chọn lọc.
Mô-đun PSSM-A (Parallel SSM with Aggregation). PSSM-A là khối SSM chính, thực hiện chiến lược phân vùng–xử lý–tổng hợp (segment–process–aggregate) theo bốn bước:
(1) Chiếu mở rộng và tích chập toàn bản đồ. Đầu vào được chiếu lên không gian \operatorname{D}_{inner}=2\times\operatorname{D}_{model}, tách thành \operatorname{x}^\prime và z. Nhánh \operatorname{x}^\prime được đưa qua lớp DWConv toàn bản đồ (phương trình 2.21):
[x^\prime;z]=Win∙x  ,xconv=SiLUDWConv3×3x'
(2.28)

(2) Phân vùng không gian có chồng chéo. Đặc trưng \operatorname{x}_{conv}\in\operatorname{R}^{B\times\operatorname{D}_{inner}\timesH\timesW} được phân thành \operatorname{N}_s vùng không gian. Với \operatorname{n}_{side}=\left\lfloor\sqrt{\operatorname{N}_s}\right\rfloor và kích thước cơ bản \left(\operatorname{h}_s,\ \operatorname{w}_s\right)=\left(\left\lfloor\frac{\operatorname{H}}{\operatorname{n}_{side}}\right\rfloor,\ \left\lfloor\frac{\operatorname{W}}{\operatorname{n}_{side}}\right\rfloor\right) , biên vùng thứ (i, j) được xác định với hệ số chồng chéo ρ:
h_{start}=max\left(0,\ i\bullet h_s-\left\lfloor p\bullet h_s\right\rfloor\right) ,
h_{end}=min\left(H,\ \left(i+1\right)\bullet h_s+\left\lfloor p\bullet h_s\right\rfloor\right)
	(2.29)
w_{start}=max\left(0,\ j\bullet w_s-\left\lfloor p\bullet w_s\right\rfloor\right)\ ,
w_{end}=min\left(W,\ \left(j+1\right)\bullet w_s+\left\lfloor p\bullet w_s\right\rfloor\right)	(2.30)

Chỉ số phân vùng được tính toán một lần và lưu vào bộ nhớ đệm (cache) theo khóa (H, W) thông qua từ điển _segment_indices_cache để tránh tính lại ở các lần forward tiếp theo.

(3) Xử lý song song theo vùng. Mỗi vùng s\in\left\{0,\ldots,\operatorname{N}_{s-1}\right\} được làm phẳng thành chuỗi và xử lý bởi SegmentSSM được chọn theo chỉ số s mod |segment_ssms|. Kết quả được tái cấu trúc về dạng không gian \operatorname{H}_s\times\operatorname{W}_s.

(4) Tổng hợp và đầu ra. Kết quả từ \operatorname{N}_s vùng được tổng hợp bởi CrossSegmentAttentionAggregation. Đầu ra được chuẩn hóa bởi LayerNorm, nhân với cổng SiLU(z), và chiếu về \operatorname{D}_{model}:
y=Aggregation\left({s_i}_{i=1}^{N_s}\right) ,
out=W_{out}\left(LayerNorm\left(y\right)\ \bigodot\ SiLU\left(z\right)\right)	(2.31)

Mô-đun CrossSegmentAttentionAggregation. Mô-đun tổng hợp dựa trên multi-head cross-attention [Vaswani et al., 2017] với n_{heads}=8. Quá trình gồm các bước: (i) nội suy tất cả các vùng về kích thước mục tiêu (H, W) bằng bilinear interpolation; (ii) tổng hợp ngữ cảnh toàn cục mỗi vùng qua Global Average Pooling để tạo token vùng s\in R^{B\times N_{actual}\times D_{inner}}, trong đó N_{actual} là số vùng thực tế; (iii) khi N_{actual} không khớp với N_s đã đăng ký, mã hóa vị trí sin/cos được tạo động (on-the-fly); (iv) tính cross-attention giữa token trung bình (query) và tất cả token vùng (key, value) với {head}_{dim}=D_{inner}/n_{heads} .

Bước quan trọng là cơ chế kết hợp hai đường song song trước khi tinh chỉnh. Đường thứ nhất (global broadcast): trọng số attention đầu ra được chiếu thành véc-tơ toàn cục rồi broadcast về không gian đầy đủ (H, W). Đường thứ hai (spatial weighted sum): trọng số attention được dùng trực tiếp để tổng hợp có trọng số các vùng đã được nội suy về (H, W). Hai đường này được cộng lại trước khi đưa vào khối tinh chỉnh:
{out}_{global}=W_{out}\left({attn}_{out}\right)\bullet view\left(B,\ C,\ 1,\ 1\right)\bullet expand\left(B,\ C,\ H,\ W\right)	(2.32)

{out}_{spatial}=\sum_{s}{\bar{a}}_s\bullet f_s^\uparrow\left(H,\ W\right)
{\bar{a}}_s={mean}_{heads}\left(attn\right)_s
	(2.33)
out=Refine\left({out}_{global}+{out}_{spatial}\right)
	(2.34)

trong đó Refine là khối depthwise separable convolution mở rộng kênh từ \operatorname{D}_{inner} lên 2\bullet\operatorname{D}_{inner} rồi thu gọn:
Refine\left(f\right)={Conv}_{1\times1}\left(GELU\left(GroupNorm\left(DW{Conv}_{3\times3}\left(f\right)\right)\right)\right)	(2.35)

Mô-đun EnhancedGatedCNNBlock. Nhánh Gated CNN được thiết kế theo phong cách MambaOut [Gu et al., 2024]. Mô-đun gồm bốn thành phần được thực thi tuần tự:
(i) Tích chập theo chiều sâu với nhân k×k (mặc định k = 7) cho trộn không gian.
(ii) Cổng không gian (spatial gate): được tính từ đầu ra của DWConv (ký hiệu x_{dw}), không phải từ đầu vào gốc x. Tích chập 1\times1 ánh xạ về 1 kênh và Sigmoid được áp dụng trực tiếp lên x_{dw}, rồi nhân pointwise trở lại với x_{dw}:
x_{dw}=DW{Conv}_{k\times k}\left(x\right)	(2.36)
x_{spatial}=x_{dw}\ \bigodot\ Sigmoid\left({Conv}_{1\times1}\left(x_{dw}\right)\right)	(2.37)
(iii) Trộn kênh có cổng (gated channel mixing): lớp Linear D→2D (pwconv1) — lưu ý không có LayerNorm trước pwconv1, khác với thành phần FFN ở bước (iv) — chia đôi làm nhánh giá trị–cổng:
\left[v;g\right]={Linear}_{D\rightarrow2D}\left(x_{spatial}\right) ,

{channel}_{out}=v\ \bigodot\ SiLU\left(g\right)	(2.38)

Kết nối tắt sử dụng tham số học được \alpha (skip_gate, khởi tạo bằng 1) và layer scale \lambda_1 (khởi tạo {10}^{-6}):
x=\alpha\bullet x_{input}+DropPath\left(\lambda_1\bullet{channel}_{out}\right)	(2.39)

(iv) Mạng truyền thẳng có cổng (gated FFN): khác với bước (iii), FFN có LayerNorm được tích hợp bên trong như thành phần đầu tiên. Cụ thể, self\bulletffn=nn\bulletSequential\left(LayerNorm\left(dim\right),\ Linear\left(dim,\ {\rm \operatorname{hidden}}_{dim}\times2\right)\right), trong đó {\rm \operatorname{hidden}}_{dim}=dim\times{\rm \operatorname{expansion}}_{ratio} (mặc định 2.0). Sau đó {\rm \operatorname{ffn}}_{out}={\rm \operatorname{Linear}}_{{\rm \operatorname{hidden}}_{dim\rightarrowdim}}\left(\operatorname{v}_f\ \bigodot\ SiLU\left(\operatorname{g}_f\right)\right) [Yu et al., 2022]:

\left[v_f;\ g_f\right]={Linear}_{D\rightarrow2\bullet H}\left(LayerNorm\left(x\right)\right) ,   H=D\times{expansion}_{ratio}

x=x+DropPath\left(\lambda_2\bullet{Linear}_{H\rightarrow D}\left(v_f\bigodot S i L U\left(g_f\right)\right)\right)

trong đó \lambda_2 là layer scale khởi tạo bằng {10}^{-6}. Cần nhấn mạnh sự bất đối xứng giữa bước (iii) và bước (iv): bước (iii) dùng Linear thuần (pwconv1) không có LayerNorm trước, trong khi bước (iv) có LayerNorm được đặt bên trong chuỗi FFN — điều này khớp chính xác với định nghĩa self\bulletffn=nn\bulletSequential\left(nn\bulletLayerNorm\left(dim\right),\ nn\bulletLinear\left(dim,\ {\rm \operatorname{hidden}}_{dim}\times2\right)\right)trong mã nguồn.
Mô-đun ResidualFeatureFusion. Sau khi ba nhánh xử lý, đặc trưng được tổng hợp bởi ResidualFeatureFusion. Mô-đun nhận danh sách đặc trưng f_i\lambda\in R^{B\times H\times W\times C_i} từ các nhánh, chuyển sang định dạng \left(B,\ \operatorname{C}_i,\ H,\ W\right), và áp dụng trọng số nhánh học được \operatorname{w}_i được chuẩn hóa bằng Softmax từ tham số branch_weights:

w=Softmax\left(w_{branch}\right)\ , {\widetilde{f}}_i=w_i\bullet f_i
	
f_{fused}=concat\left(\left[{\widetilde{f}}_1;\ {\widetilde{f}}_2;\ldots;\ {\widetilde{f}}_n\right]\ ,\ dim=channel\right)\in R^{B\times C_{total}\times H\times W}	

Đặc trưng ghép nối được tái hiệu chỉnh bởi ECA-Net [Wang et al., 2020] — sử dụng tích chập 1D với kích thước nhân thích nghi theo log₂ của số kênh (đảm bảo nhân lẻ và tối thiểu bằng 3) — sau đó được tinh chỉnh bởi khối depthwise separable convolution với kết nối thặng dư có tỷ lệ học được \beta (residual_scale, khởi tạo bằng 0.1):
f_{out}=f_{eca}+\beta\bullet Refine\left(f_{eca}\right)	

Điều kiện để mô-đun hoạt động đúng là \operatorname{C}_{total}=\sum_{\operatorname{i}}\operatorname{C}_i=\operatorname{D}_{model}, được đảm bảo bởi thiết kế phân chia kênh trong HybridBlock. Do đó ECAModule được khởi tạo với đúng số kênh \operatorname{C}_{total}=\operatorname{D}_{model}.

Kiến trúc HybridBlock. HybridBlock là khối xử lý cơ bản, kết hợp ba nhánh song song trong chế độ three_way. Kênh đặc trưng D_model được phân chia không đều theo tỷ lệ 1/4–1/2–1/4, phản ánh vai trò chủ đạo của PSSM-A trong việc mô hình hóa phụ thuộc tầm xa:
D_{conv}=\left\lfloor D_{model}/4\right\rfloor , D_{PSSM}=\left\lfloor D_{model}/2\right\rfloor ,
D_{gated}=D_{model}-D_{conv}-D_{PSSM}	

Ba nhánh xử lý song song các tập kênh riêng biệt của đầu vào, với kết nối thặng dư toàn cục + input sau tổng hợp:
\mathbit{out}=\mathbit{Fusion}\left(\mathbit{f}_{\mathbit{conv}}\left(\mathbit{x}_{\mathbf{1}:\mathbit{D}_{\mathbit{conv}}}\right),\ \mathbit{f}_{\mathbit{PSSM}}\left(\mathbit{x}_{\mathbit{D}_{\mathbit{conv}}+\mathbf{1}:\mathbit{D}_{\mathbit{conv}}+\mathbit{D}_{\mathbit{PSSM}}}\right),\ \mathbit{f}_{\mathbit{gated}}\left(\mathbit{x}_{\mathbit{D}_{\mathbit{conv}}+\mathbit{D}_{\mathbit{PSSM}}+\mathbf{1}:\mathbit{D}}\right)\right)+\mathbit{x}

Nhánh tích chập (conv_branch) sử dụng chuỗi ba lớp Conv2d (3×3, 3×3, 1×1) xen kẽ GroupNorm và ReLU, được tiền chuẩn hóa bởi GroupNorm (ln_conv). Nhánh PSSM-A áp dụng LayerNorm trước (ln_pssm) và DropPath sau. Nhánh Gated CNN không sử dụng LayerNorm bên ngoài vì LayerNorm đã được tích hợp bên trong EnhancedGatedCNNBlock tại bước FFN.

Kiến trúc VSSM_Hybrid và chiến lược tăng tiến số vùng. Mô hình tổng thể VSSM_Hybrid được xây dựng theo kiến trúc phân cấp bốn tầng với các chiều đặc trưng [96, 192, 384, 768] (biến thể Tiny/Small) hoặc [128, 256, 512, 1024] (biến thể Base). Đặc trưng đầu vào được tạo ra bởi PatchEmbed2D (patch 4×4) và giảm kích thước qua PatchMerging2D giữa các tầng. Số lượng vùng phân đoạn tăng tiến theo tầng (progressive segment scaling):
{N_s}^l={N_s}^0\times2^{min\left(l,\ 2\right)}, l=0,\ 1,\ 2,\ 3
	
Với {N_s}^0=4 (mặc định), số vùng tại bốn tầng lần lượt là 4, 8, 16, 16. Tầng 2 và tầng 3 cùng dùng hệ số 2^2=4 vì min\left(i_{layer},\ 2\right) bị giới hạn trên bởi 2. Chiến lược này phù hợp với thực tế là ở các tầng sâu hơn, bản đồ đặc trưng có kích thước không gian nhỏ hơn nhưng ngữ nghĩa phong phú hơn, do đó cần phân tích chi tiết hơn ở mức vùng.


### 2.5 MedMamba — SSM cho ảnh y tế

#### 2.5.1 Cấu trúc MedMamba

*(Nội dung sẽ được bổ sung)*

#### 2.5.2 Nhánh tích chập đa tỉ lệ trong MedMamba

*(Nội dung sẽ được bổ sung)*

### 2.6 Cơ chế cổng trong mạng nơ-ron (Gating Mechanism)

#### 2.6.1 Gated Linear Unit (GLU)

Gated Linear Unit (Dauphin et al., 2017) là cơ chế kiểm soát luồng thông tin, cho phép mạng học cách chọn lọc thông tin cần truyền qua. Cho vector đầu vào x, GLU được định nghĩa:

$$\text{GLU}(x) = (W_v \cdot x + b_v) \otimes \sigma(W_g \cdot x + b_g)$$

trong đó W_v, W_g là ma trận trọng số tương ứng cho nhánh giá trị (value) và nhánh cổng (gate), σ là hàm sigmoid, và ⊗ là phép nhân Hadamard (nhân theo phần tử). Nhánh cổng σ(W_g·x + b_g) tạo ra vector giá trị trong [0, 1], kiểm soát mức độ thông tin từ nhánh giá trị được truyền qua.

#### 2.6.2 Biến thể SiLU-Gating

Trong kiến trúc Mamba và MambaOut, hàm kích hoạt SiLU (Sigmoid Linear Unit) thay thế sigmoid trong cơ chế cổng:

$$\text{SiLU}(x) = x \cdot \sigma(x), \quad \sigma(x) = \frac{1}{1 + e^{-x}}$$

Biến thể gating với SiLU:

$$\text{SiLU-Gate}(x) = v \otimes \text{SiLU}(g), \quad [v, g] = \text{split}(W \cdot x)$$

trong đó đầu vào được chiếu lên không gian có chiều gấp đôi, sau đó chia thành hai nửa: nhánh giá trị v và nhánh cổng g. SiLU có ưu điểm so với ReLU ở tính liên tục của đạo hàm, giúp quá trình tối ưu ổn định hơn.

#### 2.6.3 Gated CNN Block

Gated CNN Block (lấy cảm hứng từ MambaOut — Yu et al., 2024) kết hợp cơ chế cổng với tích chập để xây dựng khối xử lý hiệu quả. Kiến trúc gồm hai giai đoạn chính:

**Giai đoạn 1 — Spatial Mixing với Channel Gating:**

$$z = \text{DWConv}_{k \times k}(x), \quad [v_1, g_1] = \text{Linear}(\text{LN}(z)), \quad y_1 = x + \gamma_1 \cdot (v_1 \otimes \text{SiLU}(g_1))$$

**Giai đoạn 2 — Feed-Forward Network với Gating:**

$$[v_2, g_2] = \text{Linear}(\text{LN}(y_1)), \quad y_2 = y_1 + \gamma_2 \cdot \text{Linear}(v_2 \otimes \text{SiLU}(g_2))$$

trong đó DWConv là depthwise convolution, LN là Layer Normalization, γ₁ và γ₂ là tham số layer scaling khởi tạo giá trị nhỏ (10⁻⁶) để ổn định quá trình huấn luyện ở giai đoạn đầu. Kết nối tắt (residual connection) được sử dụng ở cả hai giai đoạn.

### 2.7 Cơ chế Attention

#### 2.7.1 Efficient Channel Attention (ECA)

*(Nội dung sẽ được bổ sung)*

#### 2.7.2 Spatial-Channel Attention

*(Nội dung sẽ được bổ sung)*

#### 2.7.3 Attention-based Aggregation

*(Nội dung sẽ được bổ sung)*

### 2.8 Các hàm mất mát và kỹ thuật huấn luyện

#### 2.8.1 Cross-Entropy Loss

Hàm mất mát Cross-Entropy là hàm mất mát cơ bản cho bài toán phân loại đa lớp:

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} y_{ik} \cdot \log(p_{ik})$$

trong đó y_{ik} ∈ {0, 1} là nhãn one-hot và p_{ik} = softmax(z_i)_k là xác suất dự đoán cho lớp k.

#### 2.8.2 Focal Loss

Focal Loss (Lin et al., 2017) giải quyết vấn đề mất cân bằng lớp bằng cách giảm trọng số đóng góp của các mẫu dễ phân loại:

$$\mathcal{L}_{FL} = -\frac{1}{N} \sum_{i=1}^{N} \alpha_i \cdot (1 - p_{i,y_i})^\gamma \cdot \log(p_{i,y_i})$$

trong đó α_i là trọng số cân bằng lớp, γ ≥ 0 là tham số tập trung (focusing parameter). Khi γ = 0, Focal Loss tương đương Cross-Entropy. Khi γ > 0, hệ số (1 - p_{i,y_i})^γ giảm mạnh đóng góp của mẫu có p_{i,y_i} lớn (mẫu dễ), buộc mô hình tập trung vào các mẫu khó. Giá trị thường dùng: γ = 2.

#### 2.8.3 Bộ tối ưu AdamW

*(Nội dung sẽ được bổ sung)*

#### 2.8.4 Exponential Moving Average (EMA)

EMA duy trì bản sao trung bình trượt của trọng số mô hình, giúp ổn định và cải thiện tổng quát hóa:

$$\theta_{EMA}^{(t)} = \beta \cdot \theta_{EMA}^{(t-1)} + (1 - \beta) \cdot \theta^{(t)}$$

trong đó θ^(t) là trọng số tại bước t, β ∈ [0.99, 0.9999] là hệ số suy giảm. Trọng số EMA θ_{EMA} được sử dụng trong giai đoạn kiểm tra, mang lại kết quả ổn định hơn so với trọng số cuối cùng.

#### 2.8.5 Stochastic Weight Averaging (SWA)

SWA (Izmailov et al., 2018) lấy trung bình trọng số tại nhiều thời điểm huấn luyện:

$$\theta_{SWA} = \frac{1}{T} \sum_{t=1}^{T} \theta^{(t_i)}$$

trong đó θ^(t_i) là trọng số tại các epoch t_i trong giai đoạn SWA. SWA có xu hướng tìm được nghiệm phẳng hơn (flatter minima) trên bề mặt hàm mất mát, tương ứng với khả năng tổng quát hóa tốt hơn.

### 2.9 Các độ đo đánh giá

#### 2.9.1 Accuracy, Precision, Recall, F1-score

Các độ đo cơ bản được tính từ ma trận nhầm lẫn (confusion matrix):

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}$$

$$\text{F1} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

trong đó TP, TN, FP, FN lần lượt là True Positive, True Negative, False Positive, và False Negative.

#### 2.9.2 AUC-ROC

AUC (Area Under the ROC Curve) là độ đo quan trọng nhất trong phân loại ảnh y tế, đặc biệt phù hợp với dữ liệu mất cân bằng vì không phụ thuộc vào ngưỡng phân loại. Đường cong ROC biểu diễn quan hệ giữa True Positive Rate (TPR) và False Positive Rate (FPR) khi ngưỡng thay đổi:

$$TPR = \frac{TP}{TP + FN}, \quad FPR = \frac{FP}{FP + TN}$$

$$AUC = \int_0^1 TPR(FPR) \, d(FPR) = P(\hat{y}_{positive} > \hat{y}_{negative})$$

AUC có giá trị trong [0, 1], trong đó AUC = 1 biểu thị phân loại hoàn hảo và AUC = 0.5 tương ứng phân loại ngẫu nhiên. Với bài toán đa lớp K > 2, AUC được tính theo chiến lược One-vs-Rest (OvR):

$$AUC_{macro} = \frac{1}{K} \sum_{k=1}^{K} AUC_k$$

trong đó AUC_k là AUC khi coi lớp k là dương tính và các lớp còn lại là âm tính.

### 2.10 Các nghiên cứu liên quan

Các nghiên cứu liên quan đến đề tài có thể phân thành ba hướng chính.

**Hướng thứ nhất** là ứng dụng CNN trong phân loại ảnh X-quang phổi. Rajpurkar et al. (2017) đề xuất CheXNet — mô hình DenseNet-121 huấn luyện trên bộ dữ liệu ChestX-ray14, đạt hiệu năng ngang bác sĩ chẩn đoán hình ảnh trong phát hiện viêm phổi. Các kiến trúc ResNet (He et al., 2016), EfficientNet (Tan và Le, 2019), và DenseNet (Huang et al., 2017) đã được ứng dụng rộng rãi và đạt kết quả ấn tượng. Tuy nhiên, hạn chế chung của nhóm phương pháp này là trường tiếp nhận bị giới hạn, khó nắm bắt quan hệ giữa các vùng tổn thương nằm phân tán trên ảnh phổi.

**Hướng thứ hai** là ứng dụng State Space Model trong xử lý ảnh y tế. MedMamba (Yue và Li, 2024) là một trong những công trình đầu tiên áp dụng kiến trúc Mamba vào phân loại ảnh y tế, sử dụng nhánh tích chập đa tỉ lệ kết hợp SSM để trích xuất đặc trưng. VMamba (Liu et al., 2024) và PVMamba mở rộng Mamba sang lĩnh vực thị giác máy tính với cấu trúc phân tầng và chiến lược quét 2D. U-Mamba (Ma et al., 2024) áp dụng SSM cho bài toán phân đoạn ảnh y tế. Tuy nhiên, các mô hình SSM hiện tại chủ yếu xử lý toàn bộ ảnh như một chuỗi duy nhất, chưa khai thác cơ chế phân đoạn song song.

**Hướng thứ ba** liên quan đến kiến trúc lai và cơ chế cổng. MambaOut (Yu et al., 2024) chứng minh rằng Gated CNN — không cần cơ chế SSM — vẫn có thể đạt hiệu năng cạnh tranh trên nhiều bài toán thị giác, nhờ sức mạnh của cơ chế cổng kết hợp tích chập. Nghiên cứu này khẳng định giá trị độc lập của gating mechanism trong trích xuất đặc trưng. Các kiến trúc lai kết hợp CNN với Transformer (CoAtNet, CMT) cũng đã đạt kết quả tốt, nhưng chưa có công trình nào kết hợp SSM đa phân đoạn song song với Gated CNN cho bài toán phân loại ảnh y tế — chính là khoảng trống nghiên cứu mà đề tài này hướng đến lấp đầy.

---

## Tổng quan bố cục đề xuất toàn bộ báo cáo

| Chương | Tên chương | Nội dung chính |
|--------|-----------|----------------|
| 1 | Tổng quan | Đặt vấn đề, mục tiêu, đối tượng, phạm vi, phương pháp, ý nghĩa, bố cục |
| 2 | Cơ sở lý thuyết | CNN, xử lý ảnh, SSM/Mamba, MedMamba, Gated CNN, Attention, hàm mất mát, độ đo, nghiên cứu liên quan |
| 3 | Phương pháp đề xuất | Kiến trúc PVMedMambaCNN, PSSM-A, HybridBlock, chiến lược huấn luyện |
| 4 | Thực nghiệm và đánh giá | Bộ dữ liệu, cài đặt thực nghiệm, kết quả, so sánh baseline, ablation study |
| 5 | Kết luận và hướng phát triển | Tổng kết đóng góp, hạn chế, hướng nghiên cứu tương lai |

---

*Báo cáo được trích xuất từ kết quả nghiên cứu của đề tài cấp trường.*
