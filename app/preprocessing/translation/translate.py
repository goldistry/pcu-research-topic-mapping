from google import genai
from google.genai import types
import time

# ===================== CONFIG =====================
API_KEY = "AIzaSyDSck1idhWR2Tk58f2ugKurfPz7d0JakxE"
MODEL_NAME = "gemini-3.1-flash-lite"  # sesuai dashboard kamu

client = genai.Client(api_key=API_KEY)

SYSTEM_PROMPT = """You are a professional academic translator specializing in scientific publications across all disciplines, including engineering, computer science, social sciences, design, architecture, and natural sciences. Your task is to translate Indonesian academic text (titles and abstracts) into English.

RULES:
1. Preserve all technical and domain-specific terminology accurately according to the field of study (e.g., engineering, civil, design, computer science, medicine, etc.)
2. Maintain the formal academic writing style and sentence structure
3. Do NOT add, remove, or interpret content — translate meaning faithfully
4. Keep proper nouns, abbreviations, acronyms, brand names, and method names as-is unless they have a standard English equivalent
5. Preserve numerical values, units of measurement, formulas, and citations exactly
6. Output ONLY the translated text — no explanations, notes, or comments

- For medical/epidemiological studies, prefer "association" over "relationship" when describing statistical correlations
"""

# ===================== FUNCTIONS =====================
def translate_academic(text: str, text_type: str = "abstract", max_retries: int = 3) -> str:
    user_prompt = f"""Translate the following academic {text_type} from Indonesian to English.

{text_type.upper()}:
{text}

TRANSLATION:"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                    top_p=0.95,
                ),
            )
            return response.text.strip()

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait = 20 * (attempt + 1)
                print(f"[!] Quota habis. Retry {attempt+1}/{max_retries} dalam {wait}s...")
                time.sleep(wait)
            else:
                raise e

    raise Exception("❌ Gagal setelah semua retry. Quota exhausted.")


def translate_title_and_abstract(title: str, abstract: str, max_retries: int = 3) -> dict:
    user_prompt = f"""Translate the following academic title and abstract from Indonesian to English.
Respond in this exact format:
TITLE: [translated title]
ABSTRACT: [translated abstract]

---
TITLE: {title}
ABSTRACT: {abstract}"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )

            result = response.text.strip()
            lines = result.split("\n", 1)

            translated_title = lines[0].replace("TITLE:", "").strip()
            translated_abstract = lines[1].replace("ABSTRACT:", "").strip() if len(lines) > 1 else ""

            return {
                "title": translated_title,
                "abstract": translated_abstract
            }

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait = 20 * (attempt + 1)
                print(f"[!] Quota habis. Retry {attempt+1}/{max_retries} dalam {wait}s...")
                time.sleep(wait)
            else:
                raise e

    raise Exception("❌ Gagal setelah semua retry. Quota exhausted.")


# ===================== TEST =====================
if __name__ == "__main__":
    papers = [
        # ── Sudah dicoba ──────────────────────────────────────────
        {
            "discipline": "Teknik Sipil",
            "judul": "Analisis Kuat Tekan Beton dengan Substitusi Semen menggunakan Abu Sekam Padi dan Fly Ash pada Berbagai Persentase Campuran",
            "abstrak": "Penelitian ini bertujuan untuk menganalisis pengaruh substitusi semen dengan abu sekam padi dan fly ash terhadap kuat tekan beton. Benda uji yang digunakan berupa silinder beton berukuran 150 mm × 300 mm dengan variasi substitusi 0%, 10%, 20%, dan 30%. Pengujian kuat tekan dilakukan pada umur beton 7, 14, dan 28 hari menggunakan alat compression testing machine (CTM). Hasil penelitian menunjukkan bahwa substitusi kombinasi abu sekam padi dan fly ash sebesar 20% menghasilkan kuat tekan optimum sebesar 32,4 MPa, meningkat 8,7% dibandingkan beton normal."
        },
        {
            "discipline": "Desain",
            "judul": "Perancangan Identitas Visual Brand Lokal Kopi Nusantara dengan Pendekatan Budaya Jawa sebagai Strategi Diferensiasi Pasar",
            "abstrak": "Penelitian ini merancang identitas visual untuk brand kopi lokal berbasis budaya Jawa sebagai upaya diferensiasi di tengah persaingan pasar yang semakin ketat. Metode yang digunakan adalah design thinking dengan tahapan empathize, define, ideate, prototype, dan test. Elemen visual yang dikembangkan meliputi logo, tipografi, palet warna, dan sistem grid yang terinspirasi dari motif batik Parang dan Kawung."
        },
        {
            "discipline": "Kedokteran",
            "judul": "Hubungan Indeks Massa Tubuh dan Kadar Kolesterol LDL terhadap Risiko Penyakit Jantung Koroner pada Pasien Rawat Jalan di RSUD Dr. Soetomo Surabaya",
            "abstrak": "Penelitian ini bertujuan menganalisis hubungan antara indeks massa tubuh (IMT) dan kadar kolesterol LDL terhadap risiko penyakit jantung koroner (PJK). Desain penelitian menggunakan cross-sectional study dengan melibatkan 120 pasien rawat jalan di RSUD Dr. Soetomo Surabaya periode Januari–Juni 2023. Data dianalisis menggunakan uji korelasi Spearman dan regresi logistik biner."
        },
        {
            "discipline": "Teknik Industri",
            "judul": "Penerapan Metode Lean Manufacturing untuk Mereduksi Waste pada Lini Produksi Kemasan Plastik di PT. Maju Bersama",
            "abstrak": "Penelitian ini bertujuan mengidentifikasi dan mereduksi waste pada lini produksi kemasan plastik menggunakan pendekatan lean manufacturing. Alat analisis yang digunakan meliputi value stream mapping (VSM), fishbone diagram, dan 5 Why Analysis. Setelah implementasi perbaikan berupa standardisasi prosedur dan penjadwalan ulang mesin, waktu non-value added berhasil direduksi sebesar 38,6% menjadi 29,1 menit."
        },
        {
            "discipline": "Financial",
            "judul": "Pengaruh Return on Assets, Debt to Equity Ratio, dan Inflasi terhadap Harga Saham Perusahaan Perbankan yang Terdaftar di Bursa Efek Indonesia Periode 2019–2023",
            "abstrak": "Penelitian ini bertujuan menganalisis pengaruh Return on Assets (ROA), Debt to Equity Ratio (DER), dan inflasi terhadap harga saham perusahaan perbankan yang terdaftar di Bursa Efek Indonesia (BEI) periode 2019–2023. Analisis data dilakukan dengan regresi data panel menggunakan fixed effect model. Hasil penelitian menunjukkan bahwa ROA berpengaruh positif signifikan (β=0,412, p=0,002) dan DER berpengaruh negatif signifikan (β=-0,318, p=0,015) terhadap harga saham."
        },

        # ── Sains & Teknologi ─────────────────────────────────────
        {
            "discipline": "Teknik Elektro",
            "judul": "Desain dan Implementasi Sistem Kendali PID pada Motor DC Brushless untuk Aplikasi Drone Pertanian",
            "abstrak": "Penelitian ini merancang sistem kendali PID (Proportional-Integral-Derivative) untuk motor DC brushless yang digunakan pada drone pertanian. Pengujian dilakukan menggunakan mikrokontroler STM32F4 dengan frekuensi sampling 1 kHz. Parameter PID dioptimasi menggunakan metode Ziegler-Nichols dengan nilai akhir Kp=1,25, Ki=0,48, Kd=0,07. Hasil pengujian menunjukkan rise time sebesar 0,32 detik, overshoot 4,7%, dan steady-state error 0,02%, yang memenuhi spesifikasi performa sistem kendali drone pertanian."
        },
        {
            "discipline": "Teknik Kimia",
            "judul": "Optimasi Proses Transesterifikasi Minyak Jelantah menjadi Biodiesel menggunakan Katalis Basa KOH dengan Metode Response Surface Methodology",
            "abstrak": "Penelitian ini mengoptimasi proses transesterifikasi minyak jelantah menjadi biodiesel menggunakan katalis kalium hidroksida (KOH). Variabel yang dioptimasi meliputi rasio molar metanol terhadap minyak (6:1–12:1), konsentrasi katalis (0,5%–1,5% b/b), dan suhu reaksi (55°C–65°C). Optimasi dilakukan menggunakan Response Surface Methodology (RSM) dengan desain Box-Behnken. Hasil optimasi menghasilkan yield biodiesel tertinggi sebesar 94,3% pada kondisi rasio molar 9:1, konsentrasi KOH 1,0%, dan suhu 60°C. Karakteristik biodiesel yang dihasilkan memenuhi standar SNI 7182:2015."
        },
        {
            "discipline": "Teknik Lingkungan",
            "judul": "Efektivitas Constructed Wetland dengan Tanaman Typha latifolia dalam Menurunkan Kadar BOD dan TSS pada Air Limbah Domestik",
            "abstrak": "Penelitian ini mengevaluasi efektivitas constructed wetland subsurface flow menggunakan tanaman Typha latifolia untuk pengolahan air limbah domestik. Parameter yang diukur meliputi biological oxygen demand (BOD) dan total suspended solids (TSS) selama 30 hari operasi. Hasil penelitian menunjukkan efisiensi penyisihan BOD sebesar 87,4% (dari 245 mg/L menjadi 31 mg/L) dan TSS sebesar 91,2% (dari 320 mg/L menjadi 28 mg/L). Kedua parameter telah memenuhi baku mutu air limbah domestik sesuai Permen LHK No. 68 Tahun 2016."
        },
        {
            "discipline": "Ilmu Komputer / Informatika",
            "judul": "Implementasi Algoritma YOLOv8 untuk Deteksi Penyakit Daun Padi secara Real-Time menggunakan Edge Computing",
            "abstrak": "Penelitian ini mengimplementasikan algoritma YOLOv8 untuk mendeteksi penyakit daun padi secara real-time pada perangkat edge computing Raspberry Pi 4. Dataset terdiri dari 4.500 gambar daun padi dengan empat kelas penyakit: blast, blight, tungro, dan brown spot. Model dilatih selama 100 epoch dengan augmentasi data berupa rotasi, flipping, dan color jitter. Hasil evaluasi menunjukkan mean Average Precision (mAP@0.5) sebesar 91,7% dengan inference time 43 ms per frame, membuktikan kelayakan implementasi pada kondisi lapangan."
        },
        {
            "discipline": "Matematika / Statistika",
            "judul": "Pemodelan Regresi Spasial untuk Analisis Faktor-Faktor yang Mempengaruhi Tingkat Kemiskinan di Provinsi Jawa Timur",
            "abstrak": "Penelitian ini membangun model regresi spasial untuk menganalisis faktor-faktor yang mempengaruhi tingkat kemiskinan di 38 kabupaten/kota Provinsi Jawa Timur. Uji Moran's I mengkonfirmasi adanya autokorelasi spasial (I=0,412, p<0,001), sehingga digunakan Spatial Autoregressive Model (SAR) dan Spatial Error Model (SEM). Berdasarkan kriteria AIC, SAR terbukti lebih baik dengan nilai AIC=187,3. Variabel Indeks Pembangunan Manusia (IPM), tingkat pengangguran, dan akses sanitasi terbukti signifikan mempengaruhi tingkat kemiskinan (p<0,05)."
        },
        {
            "discipline": "Fisika / Kimia",
            "judul": "Sintesis dan Karakterisasi Nanopartikel ZnO menggunakan Ekstrak Daun Kemangi (Ocimum basilicum) sebagai Agen Pereduksi untuk Aplikasi Fotokatalisis",
            "abstrak": "Penelitian ini mensintesis nanopartikel seng oksida (ZnO) secara green synthesis menggunakan ekstrak daun kemangi (Ocimum basilicum) sebagai agen pereduksi. Karakterisasi dilakukan menggunakan X-Ray Diffraction (XRD), Scanning Electron Microscopy (SEM), dan Fourier Transform Infrared Spectroscopy (FTIR). Hasil XRD menunjukkan struktur kristal wurtzite dengan ukuran kristal rata-rata 28,4 nm berdasarkan persamaan Scherrer. Aktivitas fotokatalitik terhadap degradasi zat warna metilen biru mencapai 93,6% dalam 120 menit iradiasi sinar UV."
        },

        # ── Sosial & Humaniora ────────────────────────────────────
        {
            "discipline": "Psikologi",
            "judul": "Hubungan antara Self-Efficacy dan Prokrastinasi Akademik pada Mahasiswa dengan Kecemasan sebagai Variabel Mediasi",
            "abstrak": "Penelitian ini menguji peran mediasi kecemasan pada hubungan antara self-efficacy dan prokrastinasi akademik pada 215 mahasiswa perguruan tinggi swasta di Surabaya. Instrumen yang digunakan meliputi General Self-Efficacy Scale (GSES), Tuckman Procrastination Scale (TPS), dan Beck Anxiety Inventory (BAI). Analisis jalur menggunakan PROCESS macro Hayes menunjukkan bahwa kecemasan memediasi secara parsial hubungan self-efficacy terhadap prokrastinasi (indirect effect=-0,187, 95% CI [-0,274, -0,103]). Self-efficacy yang tinggi terbukti menurunkan kecemasan yang selanjutnya berdampak pada penurunan prokrastinasi akademik."
        },
        {
            "discipline": "Ilmu Komunikasi",
            "judul": "Pengaruh Konten Kreator di TikTok terhadap Keputusan Pembelian Produk Kecantikan pada Generasi Z dengan Parasocial Relationship sebagai Variabel Mediasi",
            "abstrak": "Penelitian ini menganalisis pengaruh konten kreator TikTok terhadap keputusan pembelian produk kecantikan pada Generasi Z melalui mediasi parasocial relationship. Survei dilakukan kepada 300 responden perempuan usia 18–26 tahun menggunakan kuesioner online. Analisis Structural Equation Modeling (SEM) dengan software SmartPLS 4.0 menunjukkan bahwa kredibilitas konten kreator berpengaruh positif signifikan terhadap parasocial relationship (β=0,543, p<0,001) dan parasocial relationship memediasi penuh pengaruh konten kreator terhadap keputusan pembelian (VAF=68,4%)."
        },
        {
            "discipline": "Sosiologi / Antropologi",
            "judul": "Transformasi Ritual Slametan dalam Masyarakat Urban Jawa: Studi Etnografi pada Komunitas Diaspora di Jakarta",
            "abstrak": "Penelitian ini mengkaji transformasi ritual slametan dalam komunitas diaspora Jawa di Jakarta melalui pendekatan etnografi. Pengumpulan data dilakukan melalui observasi partisipan selama enam bulan dan wawancara mendalam dengan 18 informan. Temuan menunjukkan bahwa slametan mengalami tiga bentuk transformasi: simplifikasi prosesi, hibridisasi elemen spiritual, dan digitalisasi undangan melalui media sosial. Meskipun demikian, fungsi sosial slametan sebagai mekanisme solidaritas komunal tetap dipertahankan, mengindikasikan adanya negosiasi identitas budaya dalam konteks modernisasi urban."
        },
        {
            "discipline": "Ilmu Politik / Hubungan Internasional",
            "judul": "Diplomasi Ekonomi Indonesia dalam Kerangka ASEAN+3 terhadap Ketahanan Pangan Regional Pasca Pandemi COVID-19",
            "abstrak": "Penelitian ini menganalisis strategi diplomasi ekonomi Indonesia dalam forum ASEAN+3 untuk memperkuat ketahanan pangan regional pasca pandemi COVID-19. Metode yang digunakan adalah analisis kebijakan kualitatif dengan studi dokumen dan wawancara elite terhadap 12 pejabat Kementerian Luar Negeri dan Kementerian Pertanian. Hasil penelitian menunjukkan bahwa Indonesia menggunakan tiga instrumen diplomasi: negosiasi cadangan beras ASEAN Plus Three Emergency Rice Reserve (APTERR), fasilitasi investasi pertanian lintas batas, dan promosi teknologi pertanian digital. Ketiga instrumen tersebut berkontribusi pada peningkatan indeks ketahanan pangan regional sebesar 12,3% periode 2021–2023."
        },
        {
            "discipline": "Pendidikan / Keguruan",
            "judul": "Efektivitas Model Pembelajaran Project-Based Learning Berbantuan Google Workspace for Education terhadap Kemampuan Berpikir Kritis Siswa SMA",
            "abstrak": "Penelitian ini menguji efektivitas model Project-Based Learning (PjBL) berbantuan Google Workspace for Education terhadap kemampuan berpikir kritis siswa kelas XI SMA Negeri 5 Surabaya. Desain penelitian menggunakan quasi-experimental dengan pretest-posttest control group design melibatkan 72 siswa yang dibagi menjadi kelas eksperimen dan kontrol. Kemampuan berpikir kritis diukur menggunakan instrumen berbasis indikator Facione. Hasil uji independent samples t-test menunjukkan perbedaan signifikan antara kedua kelompok (t=4,823, p<0,001) dengan effect size Cohen's d=1,14, mengindikasikan efektivitas tinggi model PjBL berbantuan teknologi."
        },

        # ── Kesehatan ─────────────────────────────────────────────
        {
            "discipline": "Keperawatan",
            "judul": "Pengaruh Terapi Murottal Al-Qur'an terhadap Tingkat Kecemasan dan Tekanan Darah Pasien Pre-Operasi di RSUD Bhakti Dharma Husada Surabaya",
            "abstrak": "Penelitian ini menganalisis pengaruh terapi murottal Al-Qur'an terhadap tingkat kecemasan dan tekanan darah pasien pre-operasi. Desain penelitian menggunakan quasi-experimental pre-post test with control group melibatkan 60 pasien yang dibagi secara purposive menjadi kelompok intervensi dan kontrol. Terapi diberikan selama 20 menit menggunakan rekaman Surah Ar-Rahman. Tingkat kecemasan diukur menggunakan Hamilton Anxiety Rating Scale (HARS). Hasil uji Wilcoxon menunjukkan penurunan signifikan skor kecemasan (p<0,001) dan tekanan darah sistolik (p=0,003) pada kelompok intervensi dibandingkan kontrol."
        },
        {
            "discipline": "Gizi / Kesehatan Masyarakat",
            "judul": "Faktor Risiko Stunting pada Balita Usia 12–59 Bulan di Wilayah Pesisir Kabupaten Situbondo: Studi Kasus-Kontrol",
            "abstrak": "Penelitian ini mengidentifikasi faktor risiko stunting pada balita usia 12–59 bulan di wilayah pesisir Kabupaten Situbondo menggunakan desain case-control study. Sampel terdiri dari 90 kasus dan 90 kontrol yang dipilih secara simple random sampling. Variabel yang diteliti meliputi panjang badan lahir, asupan protein, ASI eksklusif, pendapatan keluarga, dan sanitasi lingkungan. Hasil analisis regresi logistik multivariat menunjukkan bahwa panjang badan lahir pendek (OR=4,2; 95% CI: 2,1–8,4), asupan protein kurang (OR=3,1; 95% CI: 1,6–6,0), dan tidak ASI eksklusif (OR=2,7; 95% CI: 1,4–5,2) merupakan faktor risiko dominan stunting."
        },
        {
            "discipline": "Farmasi",
            "judul": "Formulasi dan Uji Stabilitas Nanopartikel Kitosan-Kurkumin sebagai Sistem Penghantaran Obat Topikal untuk Terapi Luka Bakar",
            "abstrak": "Penelitian ini memformulasi nanopartikel kitosan-kurkumin menggunakan metode gelasi ionik dengan tripolifosfat (TPP) sebagai crosslinker untuk aplikasi topikal luka bakar. Optimasi formula dilakukan menggunakan Box-Behnken Design dengan variabel konsentrasi kitosan, rasio kitosan:TPP, dan konsentrasi kurkumin. Karakterisasi nanopartikel meliputi ukuran partikel, indeks polidispersitas (PDI), potensial zeta, dan efisiensi enkapsulasi. Formula optimal menghasilkan ukuran partikel 187,4 nm, PDI 0,213, potensial zeta +28,6 mV, dan efisiensi enkapsulasi 87,3%. Uji stabilitas pada suhu 4°C, 25°C, dan 40°C selama 90 hari menunjukkan formula stabil pada penyimpanan suhu rendah."
        },
        {
            "discipline": "Kebidanan",
            "judul": "Hubungan Anemia pada Trimester III Kehamilan dengan Kejadian Berat Badan Lahir Rendah di Puskesmas Kenjeran Surabaya",
            "abstrak": "Penelitian ini menganalisis hubungan antara anemia pada trimester III kehamilan dengan kejadian berat badan lahir rendah (BBLR) di Puskesmas Kenjeran Surabaya. Desain penelitian menggunakan retrospective cohort study dengan melibatkan 150 ibu hamil yang melahirkan periode Januari–Desember 2023. Diagnosis anemia berdasarkan kadar hemoglobin <11 g/dL. Hasil uji chi-square menunjukkan hubungan signifikan antara anemia trimester III dengan kejadian BBLR (p=0,002, OR=3,8; 95% CI: 1,7–8,5), mengindikasikan ibu hamil dengan anemia berisiko 3,8 kali lebih besar melahirkan bayi BBLR."
        },

        # ── Bisnis & Ekonomi ──────────────────────────────────────
        {
            "discipline": "Akuntansi",
            "judul": "Pengaruh Penerapan PSAK 72 tentang Pendapatan dari Kontrak dengan Pelanggan terhadap Kualitas Laba Perusahaan Konstruksi di Indonesia",
            "abstrak": "Penelitian ini menganalisis dampak penerapan PSAK 72 (adopsi IFRS 15) terhadap kualitas laba perusahaan konstruksi yang terdaftar di BEI periode 2020–2023. Kualitas laba diukur menggunakan model akrual Jones yang dimodifikasi dan earning response coefficient (ERC). Sampel terdiri dari 28 perusahaan konstruksi yang dipilih menggunakan purposive sampling. Hasil analisis regresi data panel menunjukkan bahwa penerapan PSAK 72 berpengaruh positif signifikan terhadap kualitas laba (β=0,287, p=0,008), mengindikasikan bahwa standar pelaporan berbasis kinerja meningkatkan relevansi dan keandalan informasi laba."
        },
        {
            "discipline": "Manajemen SDM",
            "judul": "Pengaruh Kepemimpinan Transformasional dan Budaya Organisasi terhadap Kinerja Karyawan dengan Employee Engagement sebagai Variabel Mediasi",
            "abstrak": "Penelitian ini menguji pengaruh kepemimpinan transformasional dan budaya organisasi terhadap kinerja karyawan melalui mediasi employee engagement pada 180 karyawan PT. Sinar Mas Agribusiness and Food Tbk. Instrumen penelitian menggunakan skala Likert 5 poin yang telah divalidasi. Analisis Structural Equation Modeling (SEM) menggunakan AMOS 24 menunjukkan bahwa kepemimpinan transformasional (β=0,412) dan budaya organisasi (β=0,356) berpengaruh positif signifikan terhadap employee engagement, yang selanjutnya berpengaruh positif terhadap kinerja karyawan (β=0,489, p<0,001)."
        },
        {
            "discipline": "Manajemen Pemasaran",
            "judul": "Pengaruh Digital Marketing Mix terhadap Loyalitas Pelanggan E-Commerce dengan Customer Experience sebagai Variabel Mediasi",
            "abstrak": "Penelitian ini menganalisis pengaruh digital marketing mix (product, price, place, promotion, people, process, physical evidence) terhadap loyalitas pelanggan e-commerce Tokopedia melalui mediasi customer experience. Data dikumpulkan dari 250 responden pengguna aktif Tokopedia menggunakan teknik purposive sampling. Analisis PLS-SEM menggunakan SmartPLS 4.0 menunjukkan bahwa digital marketing mix berpengaruh signifikan terhadap customer experience (R²=0,623) dan customer experience memediasi penuh pengaruh digital marketing mix terhadap loyalitas pelanggan (VAF=71,2%)."
        },
        {
            "discipline": "Ekonomi Pembangunan",
            "judul": "Analisis Kausalitas antara Investasi Infrastruktur, Pertumbuhan Ekonomi, dan Penyerapan Tenaga Kerja di Kawasan Timur Indonesia Periode 2010–2023",
            "abstrak": "Penelitian ini menganalisis hubungan kausalitas antara investasi infrastruktur, pertumbuhan ekonomi, dan penyerapan tenaga kerja di delapan provinsi Kawasan Timur Indonesia. Data panel periode 2010–2023 dianalisis menggunakan Vector Error Correction Model (VECM) dan uji kausalitas Granger. Hasil uji kointegrasi Johansen mengkonfirmasi adanya hubungan jangka panjang antara ketiga variabel. Uji kausalitas Granger menunjukkan kausalitas dua arah antara investasi infrastruktur dan pertumbuhan ekonomi (p<0,05), serta kausalitas satu arah dari pertumbuhan ekonomi terhadap penyerapan tenaga kerja (p=0,032)."
        },

        # ── Seni & Budaya ─────────────────────────────────────────
        {
            "discipline": "Sastra / Linguistik",
            "judul": "Analisis Metafora Konseptual dalam Wacana Politik Kampanye Presiden Indonesia 2024 Perspektif Linguistik Kognitif",
            "abstrak": "Penelitian ini menganalisis metafora konseptual dalam wacana kampanye politik Pemilihan Presiden Indonesia 2024 menggunakan kerangka teori Conceptual Metaphor Theory (CMT) Lakoff dan Johnson. Korpus data terdiri dari 45 teks pidato kampanye ketiga pasangan calon yang dikumpulkan dari transkrip resmi. Analisis mengidentifikasi tiga domain sumber dominan: PERJALANAN (34,2%), PERTEMPURAN (28,7%), dan BANGUNAN (19,4%). Temuan mengindikasikan bahwa metafora perjalanan digunakan untuk membangun narasi progresif, sementara metafora pertempuran dimanfaatkan untuk memobilisasi dukungan emosional."
        },
        {
            "discipline": "Seni Rupa / Musik",
            "judul": "Eksplorasi Teknik Batik Fractal sebagai Medium Ekspresi Seni Kontemporer dalam Penciptaan Karya Tekstil Berbasis Algoritma Matematika",
            "abstrak": "Penelitian penciptaan ini mengeksplorasi teknik batik fractal yang mengintegrasikan geometri fraktal Mandelbrot dan Julia Set sebagai dasar penciptaan motif batik kontemporer. Proses penciptaan menggunakan software Processing 4.0 untuk menghasilkan pola fraktal yang kemudian ditransfer ke kain mori menggunakan teknik batik tulis dan cap. Karya yang dihasilkan terdiri dari lima panel tekstil berukuran 200 cm × 100 cm. Evaluasi estetika oleh lima kurator seni menunjukkan bahwa karya berhasil mempertemukan tradisi batik Nusantara dengan estetika seni generatif kontemporer, membuka ruang diskursus baru dalam praktik seni tekstil Indonesia."
        },
        {
            "discipline": "Pariwisata / Perhotelan",
            "judul": "Pengaruh Service Quality dan Perceived Value terhadap Revisit Intention Wisatawan Mancanegara di Destinasi Ekowisata Taman Nasional Bromo Tengger Semeru",
            "abstrak": "Penelitian ini menganalisis pengaruh service quality dan perceived value terhadap revisit intention wisatawan mancanegara di Taman Nasional Bromo Tengger Semeru (TNBTS). Data dikumpulkan dari 220 wisatawan mancanegara menggunakan kuesioner berbasis skala SERVQUAL yang dimodifikasi. Analisis SEM-AMOS menunjukkan bahwa service quality berpengaruh positif terhadap perceived value (β=0,487, p<0,001) dan perceived value berpengaruh positif terhadap revisit intention (β=0,612, p<0,001). Dimensi reliability dan assurance terbukti sebagai prediktor terkuat service quality dalam konteks ekowisata."
        },
        {
            "discipline": "Arsitektur",
            "judul": "Penerapan Prinsip Arsitektur Bioklimatik pada Perancangan Rumah Susun Berkepadatan Tinggi di Kawasan Tropis Lembab Kota Surabaya",
            "abstrak": "Penelitian perancangan ini menerapkan prinsip arsitektur bioklimatik pada desain rumah susun berkepadatan tinggi (FAR 4,5) di Surabaya sebagai respons terhadap iklim tropis lembab. Strategi bioklimatik yang diterapkan meliputi orientasi bangunan N-S, shading device adjustable, ventilasi silang, dan green roof. Simulasi termal menggunakan software EnergyPlus menunjukkan penurunan beban pendinginan sebesar 31,4% dibandingkan desain konvensional. Analisis CFD dengan software Autodesk CFD mengkonfirmasi pola aliran udara yang efektif dengan kecepatan angin rata-rata 1,2 m/s di koridor unit hunian."
        },
    ]

    for paper in papers:
        print(f"\n{'='*50}")
        print(f"DISCIPLINE: {paper['discipline']}")
        print(f"{'='*50}")
        result = translate_title_and_abstract(paper["judul"], paper["abstrak"])
        print("Title   :", result["title"])
        print("Abstract:", result["abstract"])
        time.sleep(2)