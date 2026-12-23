"""Builds bill-line wordings from parts, so the classifier learns what the words mean instead of a fixed list of names."""
from __future__ import annotations

import random

from .domain import Cat


def _w(s):
    return [x.strip() for x in s.replace("\n", " ").split("|") if x.strip()]


ADJ = _w("""deluxe|super deluxe|semi deluxe|premium|classic|executive|standard|superior|economy|budget|luxury|royal|platinum|gold|silver|elite|regular|basic|comfort|heritage|prime|family|VIP|general|special|private|semi private|
non AC|AC|air conditioned|non air conditioned|garden view|sea view|city view|pool side|hill facing|east facing|quiet|spacious|large|small|junior|grand|imperial|diamond|sapphire|pearl|lotus|lily|jasmine|orchid""")
OCC = _w("single|twin|double|triple|shared|sharing|twin sharing|single occupancy|double occupancy|two bed|three bed|four bed|six bed|multi bed|common|private|semi private")
ROOM = _w("room|bed|suite|cabin|cubicle|bay|ward|accommodation|chamber|lodging|berth|unit bed|recliner|cot")
FEAT = _w("with attached toilet|with balcony|with sofa|with bath|with TV|with attendant couch|with fridge|with kitchenette|with lounge|with partition|with window|near nursing counter|for two patients")
AREA = _w("""orthopaedic|cardiac|surgical|medical|maternity|paediatric|neuro|oncology|gynaec|urology|renal|eye|ENT|burns|trauma|transplant|pulmonary|gastro|liver|isolation|day care|post operative|post natal|spine|rehab|female|male|children's|chemotherapy|
respiratory|stroke|neonatal|general surgery|joint replacement|dialysis|emergency|palliative|geriatric|psychiatry|vascular|infectious disease|plastic surgery|endocrine|diabetic""")
PLACE = _w("1st floor|2nd floor|3rd floor|fourth floor|7th floor|A block|B block|east wing|west wing|new block|tower 2|annexe|level 4|ground floor|north wing|old building|floor 5|wing C")
STAYW = _w("rent|charges|tariff|stay|per day|daily rate|daily charge|for the day|occupancy|24 hours|days|night charges|category|class|upgrade|half day|day charge|hire")
NAMES = _w("""Rao|Mehta|Iyer|Khan|Das|Gupta|Sharma|Patel|Reddy|Singh|Nair|Joshi|Bose|Shetty|Pillai|Kulkarni|Banerjee|Thomas|Fernandez|Chawla|Agarwal|Mishra|Verma|Naidu|Menon|Hegde|Ghosh|Sen|Roy|Malik|Ali|Ahmed|Dsouza|Mathew|Kaur|Gill|Desai|Shah|
Jain|Saxena|Tiwari|Yadav|Pandey|Chopra|Bhat|Kamath|Prasad|Murthy|Krishnan|Subramaniam|Chatterjee|Mukherjee|Dutta|Biswas|Sahoo|Mohanty|Patil|Pawar|Jadhav|More|Kale|Solanki|Trivedi|Dave|Parikh|Kapadia|Wadia|Contractor""")
SPEC = _w("""cardiologist|neurologist|nephrologist|urologist|gastroenterologist|pulmonologist|endocrinologist|oncologist|haematologist|dermatologist|rheumatologist|psychiatrist|paediatrician|neonatologist|gynaecologist|obstetrician|ophthalmologist|radiologist|
intensivist|anaesthetist|anaesthesiologist|orthopaedician|general physician|physician|diabetologist|hepatologist|pathologist|microbiologist|geriatrician|ENT specialist|pain specialist|critical care specialist|infection specialist|vascular specialist|
kidney doctor|heart doctor|skin doctor|child doctor|lung doctor|eye doctor|bone doctor|cancer doctor|sugar doctor|resident doctor|duty doctor|ward doctor|consulting doctor|primary doctor|senior consultant|junior consultant|visiting consultant|registrar|medical officer|house surgeon""")
SURG = _w("""cardiac|heart|neuro|brain|spine|general|laparoscopic|robotic|plastic|vascular|thoracic|chest|colorectal|bariatric|transplant|orthopaedic|joint replacement|knee|hip|shoulder|hand|foot|trauma|paediatric|ENT|head and neck|cancer|breast|eye|cataract|retina|
urology|kidney|gynaec|obstetric|dental|maxillofacial|hernia|gastro|liver|thyroid|assistant|second|co|chief|lead|senior|emergency|on call|cosmetic|hair transplant""")
THERAPY = _w("physiotherapy|occupational therapy|speech therapy|chest physiotherapy|respiratory therapy|rehabilitation|exercise therapy|gait training|counselling|psychotherapy|dietician|nutritionist|clinical psychologist|swallowing therapy|cardiac rehab|play therapy|lactation consultant")
DOCW = _w("fee|fees|charges|professional fee|professional charges|honorarium|visit|visits|round|rounds|daily visit|morning round|night visit|consultation|opinion|review|follow up|attendance|advice|reference visit|second opinion|bedside visit|cross consultation|assessment|standby|call out")
ANAES = _w("anaesthesia|anaesthetist|spinal anaesthesia|general anaesthesia|epidural|nerve block|local block|sedation|regional anaesthesia|caudal block|labour analgesia|monitored anaesthesia care")
OPS = _w("""appendix removal|hernia repair|mastectomy|lumpectomy|hysterectomy|myomectomy|ovarian cystectomy|caesarean|normal delivery|forceps delivery|circumcision|hydrocele|varicocele|piles surgery|fistulectomy|fissure surgery|gall bladder removal|
bowel resection|colectomy|gastrectomy|sleeve gastrectomy|splenectomy|thyroid surgery|parathyroidectomy|tonsillectomy|adenoidectomy|septoplasty|sinus surgery|mastoidectomy|tympanoplasty|grommet insertion|cataract surgery|vitrectomy|glaucoma surgery|squint correction|
corneal graft|knee replacement|hip replacement|knee arthroscopy|shoulder arthroscopy|ACL reconstruction|meniscus repair|fracture fixation|plating|nailing|spinal fusion|discectomy|laminectomy|kyphoplasty|amputation|debridement|skin grafting|flap surgery|craniotomy|burr hole|
shunt surgery|aneurysm clipping|coiling|angioplasty|bypass surgery|valve replacement|pacemaker implantation|ablation|embolectomy|AV fistula creation|varicose vein laser|nephrectomy|prostatectomy|TURP|ureteroscopy|lithotripsy|PCNL|cystoscopy|stent removal|kidney transplant|
liver resection|Whipple procedure|ERCP|endoscopic banding|polypectomy|PEG insertion|tracheostomy|intercostal drain insertion|lung resection|pleurodesis|bone marrow aspiration procedure|paracentesis|lumbar puncture|central line insertion|wound closure|abscess drainage|tendon repair|hand surgery""")
OTPLACE = _w("operation theatre|OT|theatre|operating room|OR|cath lab|catheterisation lab|labour room|delivery room|endoscopy room|procedure room|minor OT|major OT|emergency OT|hybrid theatre|modular theatre|laser room|dialysis unit|recovery room|septic OT|day care theatre|angio suite|IVF lab")
OTW = _w("charges|rent|hire|use|usage|slot|session|time|booking|per hour|2 hours|first hour|additional hour|half day|full day|complex|night surcharge|package|preparation|setup|sterilisation|instruments|equipment|lights and table")
MACHINE = _w("""C arm|laser machine|robotic arm|microscope|navigation system|harmonic generator|diathermy machine|cautery machine|heart lung machine|anaesthesia workstation|arthroscopy tower|laparoscopy set|endoscopy tower|image intensifier|phaco machine|lithotripter|dialysis machine|
ventilator in theatre|cell saver machine|drill system|power tools|ultrasonic aspirator|defibrillator|warmer in theatre|video laryngoscope|IABP machine|cryo unit|radiofrequency generator|CUSA machine|vitrectomy machine|tourniquet machine|biplane system""")
DRUG = _w("""paracetamol|ceftriaxone|cefixime|cefepime|cefoperazone sulbactam|amoxicillin|ampicillin|piperacillin|meropenem|imipenem|ertapenem|colistin|vancomycin|linezolid|teicoplanin|clindamycin|metronidazole|ciprofloxacin|ofloxacin|moxifloxacin|gentamicin|tobramycin|doxycycline|
fluconazole|voriconazole|amphotericin|caspofungin|aciclovir|oseltamivir|artesunate|albendazole|pantoprazole|esomeprazole|rabeprazole|ondansetron|domperidone|metoclopramide|drotaverine|hyoscine|tramadol|morphine|pentazocine|ketorolac|diclofenac|aceclofenac|ibuprofen|
nimesulide|gabapentin|pregabalin|phenytoin|sodium valproate|levetiracetam|carbamazepine|diazepam|lorazepam|midazolam|clonazepam|haloperidol|olanzapine|escitalopram|amitriptyline|donepezil|citicoline|piracetam|mannitol|dexamethasone|methylprednisolone|prednisolone|hydrocortisone|
insulin|metformin|glimepiride|vildagliptin|sitagliptin|dapagliflozin|telmisartan|losartan|ramipril|amlodipine|nifedipine|metoprolol|carvedilol|bisoprolol|labetalol|nitroglycerin|furosemide|torsemide|spironolactone|digoxin|amiodarone|adenosine|atorvastatin|rosuvastatin|
clopidogrel|ticagrelor|prasugrel|aspirin|warfarin|rivaroxaban|apixaban|dabigatran|heparin|enoxaparin|fondaparinux|tenecteplase|alteplase|streptokinase|reteplase|tirofiban|eptifibatide|bivalirudin|dopamine|dobutamine|noradrenaline|adrenaline|vasopressin|atropine|glycopyrrolate|
neostigmine|succinylcholine|rocuronium|vecuronium|cisatracurium|propofol|ketamine|etomidate|thiopentone|sevoflurane|desflurane|isoflurane|bupivacaine|lignocaine|ropivacaine|fentanyl|remifentanil|dexmedetomidine|salbutamol|ipratropium|budesonide|formoterol|montelukast|theophylline|
aminophylline|cetirizine|chlorpheniramine|levothyroxine|calcium carbonate|calcitriol|vitamin C|vitamin K|vitamin D3|iron sucrose|ferric carboxymaltose|folic acid|erythropoietin|filgrastim|human albumin|immunoglobulin|tetanus toxoid|rabies vaccine|hepatitis B vaccine|antisnake venom|
oxytocin|carboprost|misoprostol|magnesium sulphate|progesterone|tranexamic acid|ethamsylate|octreotide|terlipressin|somatostatin|lactulose|bisacodyl|sucralfate|ursodeoxycholic acid|silymarin|paclitaxel|carboplatin|cisplatin|cyclophosphamide|rituximab|trastuzumab|bevacizumab|
tacrolimus|mycophenolate|cyclosporine|basiliximab|zoledronic acid|teriparatide|denosumab|potassium chloride|sodium bicarbonate|calcium gluconate|dextrose|normal saline|ringer lactate|hydroxyethyl starch|amino acid infusion|lipid emulsion|povidone iodine|chlorhexidine|mupirocin|
silver sulfadiazine|tropicamide|moxifloxacin eye|prednisolone eye|xylometazoline|iohexol|iodixanol|gadolinium""")
FORMPRE = _w("Inj|Inj.|Injection|Tab|Tab.|Tablet|Cap|Capsule|Syp|Syrup|Drops|Neb|Oint|Infusion|T.|IV|Susp|Gel|Powder|Respules|Eye drops")
FORMPOST = _w("strip|vial|ampoule|bottle|sachet|sachets|tablets|capsules|syrup|injection|drip|infusion|drops|ointment|cream|gel|tube|pack of 10|10s|prefilled syringe|pen|cartridge|respules|inhaler|rotacaps|suspension|lotion|powder|suppository|patch|mouthwash|spray|solution|bag|500 ml|100 ml|kit")
DOSE = _w("5 mg|10 mg|20 mg|25 mg|40 mg|50 mg|75 mg|100 mg|150 mg|200|250 mg|300|400 mg|500 mg|600|625|650|750 mg|1 g|1.5 g|2 g|4.5 g|1 gm|2 ml|5 ml|10 ml|30 ml|50 ml|100 ml|500 ml|40 IU|5000 IU|1%|2%|5%|20%|forte|SR|XR|DSR|plus|LS|D|AT|H|MR|SP")
MISCMED = _w("""packed red cells|whole blood unit|platelet concentrate|random donor platelets|fresh frozen plasma|cryoprecipitate|single donor platelets|leucoreduced blood|blood bag issue|plasma unit|albumin bottle|oxygen per hour|oxygen gas|medical air|nitrous oxide gas|total parenteral nutrition bag|
IV fluids|IV antibiotics|medicines from pharmacy|ward medicines|discharge medicines|take home medicines|emergency drugs|OT medicines|anaesthesia drugs|chemotherapy drug|pharmacy bill|pharmacy issues|drugs and injections|contrast dye|contrast medium|radio contrast|irrigation fluid|
glycine solution|saline for irrigation|peritoneal dialysis fluid|haemodialysis solution|antivenom|antitoxin|tetanus shot|vaccine dose|oral rehydration salts|electrolyte powder|protein powder prescribed|antacid syrup|cough syrup|pain balm|antiseptic solution|surfactant vial|clotting factor VIII|
anti D injection|surgical glue drug fibrin|eye drops|ear drops|nasal spray|probiotic capsules|multivitamin syrup|iron syrup|calcium tablets|glucose powder""")
CONS = _w("""syringe|insulin syringe|needle|spinal needle|epidural needle|scalp vein set|cannula|IV cannula|cannula cap|IV set|burette set|infusion line|extension tube|stopcock|blood set|dressing|gauze|gauze roll|cotton|bandage|crepe roll|elastic bandage|plaster roll|casting tape|cast padding|
splint|finger splint|sling|brace|knee brace|wrist brace|ankle support|collar|lumbar belt|abdominal belt|stockings|gloves|sterile gloves|examination gloves|mask|cap and mask|gown|drape|drape sheet|incise drape|eye drape|apron|shoe cover|suture|absorbable suture|nylon suture|skin stapler|
stapler|linear stapler|circular stapler|stapler reload|clip applier|titanium clips|clip cartridge|trocar|port|endo bag|retrieval bag|veress needle|retractor sleeve|wound protector|suction tube|suction catheter|suction canister|drain|drain tube|drain bottle|chest tube|chest drain bottle|
urinary catheter|catheter|urine bag|condom catheter|feeding tube|nasogastric tube|endotracheal tube|tracheostomy tube|laryngeal mask|airway|bougie|breathing circuit|ventilator circuit|bacterial filter|HME filter|nebuliser mask|nebuliser kit|oxygen mask|nasal cannula|nasal prongs|BiPAP mask|CPAP mask|
CPAP circuit|central line|central venous catheter|PICC line|midline|arterial line|dialysis catheter|dialyser|bloodline tubing|fistula needle|pressure line|transducer|ECG electrode|chest leads|defib pads|cautery pencil|cautery pad|electrode tip|shaver blade|burr|drill bit disposable|saw blade|
laser fibre|vessel sealer handpiece|ultrasonic shears|ablation wand|bipolar forceps disposable|smoke evacuator tube|irrigation tubing|pump tubing|syringe pump line|guidewire|guide wire hydrophilic|diagnostic catheter|guiding catheter|microcatheter|balloon catheter|PTCA balloon|inflation device|
introducer sheath|sheath|closure device|radial band|angiography pack|haemostatic gauze|haemostat|bone wax|skin glue|tissue glue|surgical adhesive|steri strips|adhesive tape|transparent film|foam dressing|hydrocolloid dressing|silver dressing|alginate dressing|negative pressure dressing|
VAC kit|VAC canister|colostomy bag|stoma bag|urostomy bag|bed underpad|underpad|nappy sheet sterile|surgical blade|scalpel|razor|prep kit|surgical pack|sterile pack|delivery pack|biopsy needle|biopsy gun|specimen jar|sample tube|vacutainer|lancets|glucose strips|heel protector|crutches|
walker|hot pack|cold pack|gel pack|thermometer probe cover|temperature probe|warming blanket disposable|patient warmer sheet|tourniquet cuff|compression sleeve|DVT cuff|bite block|mouth gag disposable|eye shield|eye pad|nasal pack|merocel pack|ear pack|throat pack|sponge|surgical sponge|
viscoelastic|viscoelastic gel|marker pen|skin marker|camera cover|probe cover|laparoscopy sleeve|specimen bag|cement mixing bowl|pulse lavage set|sternal wire|pacing wire|cardioplegia set|oxygenator|perfusion tubing|cannula aortic|venous cannula|stabiliser device|epidural catheter kit""")
CONSBRAND = _w("""Vicryl|Prolene|Ethilon|PDS|Monocryl|Stratafix|Mersilk|Surgicel|Gelfoam|Floseal|Tisseel|Tegaderm|Opsite|Mepore|Mepitel|Allevyn|Duoderm|Kaltostat|Jelonet|Bactigras|Hemolok|Ligasure|Thunderbeat|Enseal|Echelon Flex|GIA|TA stapler|Endopath|Versaport|Foley|Ryle's|Romovac|Redivac|
Jackson Pratt|Venflon|Jelco|Angiocath|Vygon|Certofix|Arrow line|Hickman|Portex|Mallory|I-gel|Ambu bag|Terumo wire|Sion blue wire|BMW wire|Fielder wire|JL4 catheter|JR4 catheter|EBU guide|Sprinter balloon|NC balloon|Perclose|TR band|Micropore|Transpore|Dynaplast|Coban|Softroll|Scotchcast""")
SIZE = _w("6F|7F|8F|10F|14 Fr|16 Fr|18G|20G|22G|24G|3-0|2-0|4-0|1-0|no 1|no 11|5 ml|10 ml|50 cc|10 x 10|15 x 20 cm|small|medium|large|6 inch|4 inch|6.5|7.5|size 7|60 mm|45 mm|12 mm|5 mm|disposable|single use|sterile|adult|paediatric|pair|set|kit|pack|box|roll")
MAT = _w("titanium|stainless steel|SS|cobalt chrome|ceramic|PEEK|bioabsorbable|cemented|uncemented|locking|cancellous|cortical|cannulated|expandable|self expanding|drug eluting|covered|dual chamber|biological|synthetic|composite|foldable|toric|silicone|polypropylene|dual mesh")
SITE = _w("""femoral|tibial|humeral|radius|ulna|clavicle|ankle|pelvic|spinal|lumbar|cervical|cranial|hip|knee|shoulder|elbow|wrist|finger|mandible|facial|coronary|carotid|renal|biliary|ureteric|aortic|mitral|tricuspid|iliac|oesophageal|inguinal|umbilical|incisional|breast|ocular|penile|
distal femur|proximal humerus|scaphoid|calcaneum|acetabular|patellar|pedicle|rib|sternal|orbital""")
IMP = _w("""plate|plate and screws|screw|screws|locking screw|nail|rod|cage|disc|stem|head|cup|liner|tray|insert|component|prosthesis|implant|mesh|stent|stent graft|valve|ring|graft|pacemaker|pacemaker lead|ICD|loop recorder|lens|IOL|intraocular lens|anchor|suture anchor|button fixation|interference screw|
K wire|pin|external fixator|bone cement|bone substitute|bone graft|shunt|shunt system|coil|coils|occluder device|septal occluder|filter|expander|cochlear device|neurostimulator|baseplate|wedge|spacer|staple implant|flow diverter|patch graft|sling mesh|tube prosthesis|artificial joint""")
IMPBRAND = _w("""Xience|Resolute|Synergy|Orsiro|Ultimaster|Biomime|Supraflex|Yukon|Endeavor|Absorb scaffold|Zimmer Persona|Stryker Triathlon|DePuy Attune|Smith Nephew Genesis|Oxinium|Corail stem|Pinnacle cup|Exeter stem|Medtronic Micra|Azure pacemaker|Assurity|Tecnis|AcrySof|Enlite|Rayner|Panoptix|Hoya|
Symbicort mesh|Ventralight|Symbotex|Parietene|Proceed mesh|3DMax|Perceval valve|Magna Ease|Mosaic valve|Edwards Sapien|St Jude valve|Amplatzer|Pipeline|Solitaire stent|Codman|Strata shunt|Palacos|Simplex cement|Philos|Expert nail|Gamma nail|InterTAN|TightRope|ToggleLoc|FiberTak""")
ANALYTE = _w("""haemoglobin|CBC|platelet|WBC|ESR|CRP|procalcitonin|creatinine|urea|electrolytes|sodium|potassium|calcium|magnesium|phosphate|bilirubin|SGPT|liver enzymes|albumin|protein|amylase|lipase|glucose|sugar|HbA1c|cholesterol|lipid|TSH|thyroid|cortisol|vitamin B12|vitamin D|ferritin|iron|D dimer|
fibrinogen|PT INR|APTT|clotting|troponin|CK MB|BNP|lactate|ammonia|ketone|uric acid|PSA|CEA|CA 19-9|AFP|beta HCG|prolactin|FSH|testosterone|dengue|malaria|typhoid|leptospira|scrub typhus|chikungunya|influenza|covid|HIV|hepatitis B|hepatitis C|syphilis|TB|gene xpert|blood culture|urine culture|
sputum culture|pus culture|stool culture|wound culture|throat swab|CSF|pleural fluid|ascitic fluid|bone marrow|histopathology|biopsy|cytology|FNAC|frozen section|immunohistochemistry|flow cytometry|karyotype|HLA typing|tacrolimus|phenytoin|valproate|digoxin|vancomycin|blood group|cross matching|antibody screen|
Coombs|ABG|arterial gas|urine|stool|semen|sweat chloride|allergy|autoimmune|ANA|rheumatoid factor|complement|serum osmolality|osmotic|renal|kidney|liver|cardiac|coagulation|infection|fever|arthritis|anaemia|tumour|hormone|metabolic|newborn|antenatal|pre operative|surgical fitness""")
TESTW = _w("test|level|levels|assay|profile|panel|count|screen|screening|study|studies|estimation|analysis|repeat|serial|series|daily|report|reporting|examination|workup|culture and sensitivity|smear|rapid card|antigen|antibody|IgM|IgG|marker|markers|quantitative|check|monitoring|in serum|in urine|trend|microscopy|PCR")
MODAL = _w("X ray|digital X ray|portable X ray|radiograph|film|CT|CT scan|contrast CT|HRCT|MRI|MRI scan|MR|contrast MRI|ultrasound|USG|sonography|doppler|colour doppler|PET CT|bone scan|isotope scan|angiogram|CT angiography|MR angiography|scan|echo|fluoroscopy study|barium study|elastography|mammogram|3D scan")
ORGAN = _w("""chest|brain|head|skull|neck|spine|cervical spine|lumbar spine|dorsal spine|abdomen|whole abdomen|upper abdomen|pelvis|hip|knee|ankle|foot|hand|wrist|elbow|shoulder|leg|both legs|arm|heart|lungs|thorax|liver|kidney|KUB|thyroid|breast|scrotum|uterus|foetus|carotid|leg veins|arteries|coronary|orbit|
sinuses|face|jaw|temporal bone|bile duct|pancreas|prostate|bladder|whole body|joint|soft tissue|bowel|neonatal head|portal vein|renal artery""")
FUNC = _w("""ECG|ECG tracing|heart tracing|2D echo|stress echo|treadmill test|holter|ambulatory BP recording|EEG|video EEG|EMG|nerve conduction study|evoked potential|sleep study|spirometry|lung function test|DLCO|bronchoscopy|gastroscopy|endoscopy|colonoscopy|sigmoidoscopy|capsule endoscopy|diagnostic laparoscopy|
diagnostic cystoscopy|coronary angiography|fundus photography|OCT scan|perimetry|corneal topography|A scan biometry|audiometry|tympanometry|urodynamics|uroflowmetry|bone densitometry|foetal monitoring|non stress test|mantoux|skin prick test|glucometer reading|bedside sugar|lab charges|imaging charges|radiology|
pathology|biochemistry|microbiology|serology|investigations|sample handling""")
WHO = _w("attendant|relative|visitor|guest|family|companion|bystander|spouse|patient party|mother|father|patient|escort|friend")
COMFORT = _w("""meals|food|lunch|dinner|breakfast|snacks|tea|coffee|juice|soft drinks|bed|cot|mattress|pillow|blanket|lodging|room rent for relatives|stay|pass|chair|couch|towel|laundry|clothes|uniform|gown to keep|slippers|sandals|bathrobe|toiletries|soap|shampoo|toothbrush|comb|tissue box|wipes|sanitiser|
diapers|sanitary napkins|baby food|baby clothes|feeding bottle|toys|cradle|gift hamper|flowers|cake|photo|photography|video recording|newspaper|magazine|television|TV|cable TV|wifi|internet|phone calls|telephone|mobile charging|locker|safe deposit|parking|taxi|cab|transport for relatives|kettle|fridge rent|heater|
fan rent|air cooler|air conditioner extra|hot water bag|bucket|mug|bedsheet extra|linen|curtain|walker souvenir|goggles|spectacles|sunglasses|shaving|haircut|barber|salon|massage|yoga class|spa|prayer service|water bottle|mineral water|crockery|cutlery|flask|tray|mosquito repellent|room freshener|umbrella|bag|footwear""")
ADMINF = _w("""registration|admission|admission kit|file|folder|medical records|record room|documentation|certificate|birth certificate|death certificate|fitness certificate|duplicate bill|bill copy|photocopy|xerox|printing|stationery|courier|postage|CD copy|report copy|X ray copy|insurance desk|TPA desk|claim processing|
cashless processing|cashier service|administrative|admin|establishment|hospital service|service|surcharge|infrastructure|maintenance|housekeeping|cleaning|room sanitisation|waste disposal|biomedical waste|security|electricity|generator|lift use|water supply|discharge formality|discharge processing|late payment|late discharge|
cancellation|convenience|handling|miscellaneous|sundry|ID card|wrist band|name tag|notary|police intimation|medico legal|translation|membership|health card|donation|festival contribution|GST|service tax|cess|round off|ambulance parking|mortuary|embalming|hearse van""")
ADMINW = _w("fee|fees|charge|charges|cost|expenses|one time|per day|deposit|kit|")
NURSE = _w("nursing|nurse|staff nurse|sister|ward sister|nursing staff|trained nurse|special nurse|private nurse|night nurse|day nurse|ICU nurse|midwife|nursing aide|nursing assistant|male nurse|senior nurse|nurse specialist|nurse practitioner")
NURSW = _w("""charges|care|care charges|fee|fees|service|services|attention|attendance|duty|duty charges|supervision|monitoring|round the clock|per shift|per day|12 hour shift|24 hours|night duty|package|observation|procedures|support|help with feeding|for dressing change|for injections|visit|station charges|one to one|for catheter care|for wound care|
for bed bath|for drip monitoring|for turning and positioning""")
ICUU = _w("ICU|ICCU|CCU|MICU|SICU|NICU|PICU|HDU|CTICU|ITU|intensive care unit|intensive care|critical care|critical care unit|high dependency unit|step down unit|high care unit|coronary care unit|intensive therapy unit|neonatal intensive care|paediatric intensive care|life support unit")
ICUW = _w("bed|bed charges|charges|stay|per day|tariff|rent|isolation bed|cot|bed with monitor|bed with ventilator|ventilator bed|day charge|occupancy|monitored bed|room|accommodation|warmer bed|cubicle|package per day|24 hours")
INTENS = _w("intensive|critical|high care|high dependency|life support")


def phrase(cat, r: random.Random, brands):
    """One wording for a category."""
    c, p = r.choice, r.random()

    def join(*xs):
        return " ".join(x for x in xs if x)

    def opt(xs, q):
        return c(xs) if r.random() < q else ""
    dr = f"Dr {opt(list('ABCDEGHJKLMNPRSTV'), .25)} {c(NAMES)}".replace("  ", " ")
    if cat == Cat.ROOM:
        if p < .25:
            return join(c(ADJ), c(OCC), opt([f"{c(AREA)} {x}" for x in ("floor", "wing", "block", "unit", "ward")] + PLACE, .4), opt(STAYW, .2))
        if p < .5:
            return join(opt(ADJ, .6), opt(OCC, .6), c(ROOM), opt(FEAT, .2), opt(PLACE, .25), opt(STAYW, .4))
        if p < .75:
            return join(c(AREA), opt(["ward", "unit", "wing", "floor"], .6), opt(ADJ, .3), opt(OCC, .4), c(ROOM), opt(STAYW, .35))
        if p < .9:
            return join(c(["Room", "Bed", "Ward", "Accommodation", "Stay", "Boarding", "Lodging", "Occupancy"]), opt(["-", ","], .4), opt(ADJ, .5), opt(OCC, .5), opt(PLACE, .4), opt(STAYW, .6))
        return join(c(ADJ), "category" if r.random() < .3 else "", c(OCC + ROOM), c(FEAT + PLACE))
    if cat == Cat.ICU:
        if p < .55:
            return join(opt(AREA, .5), c(ICUU), c(ICUW), opt(PLACE, .15))
        return join(c(AREA), c(INTENS), opt(["care", "unit", "isolation", "monitoring"], .45), c(ICUW), opt(PLACE, .1))
    if cat == Cat.NURSING:
        return join(opt(AREA + ADJ, .4), c(NURSE), c(NURSW), opt(PLACE, .15)) if p < .75 else join(c(["Dressing", "Injection", "Wound care", "Drip", "Bedside care", "Bed bath", "Vitals monitoring", "Ward care", "Patient care", "Feeding help", "Catheter care"]), "by", c(NURSE))
    if cat == Cat.PROFESSIONAL:
        if p < .22:
            return join(c(SPEC), opt([dr], .5), c(DOCW))
        if p < .5:
            return join(c(SURG), c(["surgeon", "surgeon", "surgical team", "surgery team"]), opt([dr], .5), opt(DOCW, .7))
        if p < .65:
            return join(dr, opt([c(AREA), c(SPEC), "General Medicine", "Surgery"], .5), c(DOCW))
        if p < .8:
            return join(opt(AREA, .3), c(ANAES), c(["doctor", "team", "consultant", "fee", "charges", "professional fee", "visit", dr]), opt(["fee", "charges"], .3))
        if p < .92:
            return join(opt(AREA, .3), c(THERAPY), c(["session", "sessions", "visit", "charges", "by therapist", "fee", "bedside", "advice"]))
        return join(c(OPS), c(["surgeon fee", "doctor fee", "surgeon charges", "professional fee", "team fee"]))
    if cat == Cat.OT:
        if p < .35:
            return join(opt(OPS + AREA, .5), c(OTPLACE), c(OTW))
        if p < .55:
            return join(c(MACHINE), c(["charges", "use", "usage", "hire", "rent", "per use", "per hour", ""]))
        if p < .8:
            return join(c(["", "", "laparoscopic", "open", "robotic", "emergency", "bilateral", "left", "right", "endoscopic", "laser"]), c(OPS), c(["", "", "procedure", "charges", "package", "surgery charges", "session"]))
        return join(c(SURG + AREA), c(["theatre", "OT", "procedure room", "operating room", "surgery suite"]), c(OTW))
    if cat == Cat.PHARMACY:
        if p < .12:
            return join(c(MISCMED), opt(["issue", "charges", "x 2", "units", "supply"], .3))
        name = c(DRUG)
        if p > .5:
            name = c(brands)
            for f in (" Tablet", " Injection", " Capsule", " Syrup", " Suspension", " Cream", " Infusion", " Gel", " Ointment"):
                name = name.removesuffix(f)
            if r.random() < .6:
                name = " ".join(name.split()[:c([1, 1, 2])])
        return c([join(c(FORMPRE), name, opt(DOSE, .5)), join(name, opt(DOSE, .5), c(FORMPOST)), join(c(FORMPRE), name, opt(DOSE, .3), opt(FORMPOST, .5)), join(name, c(DOSE))])
    if cat == Cat.CONSUMABLE:
        if p < .15:
            return join(c(CONSBRAND), opt(CONS, .45), opt(SIZE, .6))
        return c([join(c(CONS), opt(SIZE, .6)), join(opt(AREA, .4), c(CONS), opt(SIZE, .5)), join(c(["disposable", "sterile", "single use", "surgical", "adhesive", "silicone", "plastic", "soft", "long", "double lumen", "triple lumen", "hydrophilic"]), c(CONS), opt(SIZE, .3))])
    if cat == Cat.IMPLANT:
        if p < .2:
            return join(c(IMPBRAND), opt(IMP, .4), opt(["3.0 x 28", "2.5 x 18", "size 4", "size C", "11 mm", "21 D", "15 x 10", "left", "right"], .5))
        return join(opt(MAT, .6), opt(SITE, .7), c(IMP), opt(["3.5 mm", "4 mm", "8 hole", "10 hole", "size 5", "3.0 x 24", "2.75 x 18", "15 x 15", "left", "right", "21 mm", "x 2", "with lead", "set"], .45))
    if cat == Cat.DIAGNOSTIC:
        if p < .45:
            return join(opt(["serum", "blood", "total", "free", "repeat", "rapid", "plasma", "bedside", "fasting"], .25), c(ANALYTE), opt(ANALYTE, .12), c(TESTW))
        if p < .8:
            return c([join(c(MODAL), c(ORGAN), opt(["AP view", "lateral", "with contrast", "plain", "both sides", "two views", "screening", "follow up", "repeat", "protocol"], .4)), join(c(ORGAN), c(MODAL), opt(["AP", "with contrast", "plain", "bilateral", "repeat", "protocol"], .3))])
        return join(opt(AREA, .15), c(FUNC), opt(["charges", "report", "repeat", "with biopsy", "bedside", "both ears", "long recording"], .35))
    if p < .45:
        return join(opt(WHO, .55), c(COMFORT), opt(["charges", "purchase", "rent", "hire", "per day", "for relatives", "for visitors", "extra", "service", "supply", "bill"], .5))
    if p < .55:
        return join(c(["Extra", "Additional", "Personal", "Guest", "Special"]), c(COMFORT), opt(["charges", "request"], .4))
    return join(c(ADMINF), c(ADMINW), opt(["to patient", "for insurer", "for relatives"], .06))


def style(s, r: random.Random):
    """The way a bill prints it: case, commas, dropped words, a department name beside it."""
    p = r.random()
    if p < .12 and s.count(" ") >= 2:
        i = s.index(" ", len(s) // 3) if " " in s[len(s) // 3:] else -1
        s = s[:i] + c_[r.randrange(3)] + s[i + 1:] if i > 0 else s
    if r.random() < .06 and len(s) > 8:
        i = r.randrange(1, len(s) - 2)
        s = s[:i] + s[i + 1:]
    return {0: s.upper(), 1: s.title(), 2: s, 3: s[:1].upper() + s[1:]}[r.choice([0, 1, 2, 3, 3])]


c_ = (", ", " - ", "/")


def dataset(n, seed, brands, avoid=()):
    """(text, category) rows. Wordings in `avoid` (test lines) are never produced."""
    r, out, avoid = random.Random(seed), [], {"".join(a.lower().split()) for a in avoid}
    mix = [10, 6, 6, 13, 10, 17, 17, 9, 16, 13]
    cats = list(Cat)
    while len(out) < n:
        k = r.choices(cats, mix)[0]
        s = style(phrase(k, r, brands), r)
        if len(s) > 3 and "".join(s.lower().split()) not in avoid:
            out.append((s, k.value))
    return out


def vocab():
    """Every word list big enough to hold some of it back."""
    return [v for k, v in globals().items() if k.isupper() and isinstance(v, list) and len(v) >= 25]
