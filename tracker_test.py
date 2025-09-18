# /python-service/src/services/pipeline.py
import os
import re
import json
import time
import shutil
import psycopg2
from datetime import datetime
from paddleocr import PaddleOCR
from pdf2image import convert_from_path
from huggingface_hub import InferenceClient
from requests.exceptions import ConnectionError, Timeout

class PDFProcessor:
    def __init__(self):
        # Initialize OCR
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
        
        self.HF_TOKEN = ""  # Replace with your actual token
        self.client = InferenceClient(
            model="meta-llama/Meta-Llama-3-8B-Instruct",
            token=self.HF_TOKEN,
            timeout=60
        )
        
        # Regex patterns for customer ID documents
        self.aadhaar_pattern = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
        self.pan_pattern = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
        self.dl_pattern = re.compile(r"\b[A-Z]{2}[0-9]{2}\s?[0-9]{11}\b")
        self.dob_pattern = re.compile(r"\b(?:0?[1-9]|[12][0-9]|3[01])[-/](?:0?[1-9]|1[0-2])[-/](?:19\d{2}|20\d{2})\b")
        
        # Regex patterns for vehicle details
        self.vin_pattern = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")
        self.engine_pattern = re.compile(r"\b[A-Z0-9]{7,12}\b")
        
        # Database connection
        self.conn = None
        self.cursor = None

    def connect_to_db(self):
        try:
            self.conn = psycopg2.connect(
                dbname="carDealer",
                user="postgres",
                password="root",
                host="localhost",
                port="5432"
            )
            self.cursor = self.conn.cursor()
            print("✅ Database connection established")
        except Exception as e:
            print(f"❌ Database connection failed: {e}")
            raise

    def close_db_connection(self):
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()

    def pdf_to_images(self, pdf_path, output_folder, poppler_path=r"C:\poppler-24.08.0\Library\bin", dpi=150, image_format='png'):
        os.makedirs(output_folder, exist_ok=True)
        print(f"Converting '{pdf_path}' to images...")

        pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)

        image_paths = []
        for idx, page in enumerate(pages, start=1):
            image_filename = os.path.join(output_folder, f"page_{idx}.{image_format}")
            page.save(image_filename, image_format.upper())
            image_paths.append(image_filename)
            print(f"Saved: {image_filename}")

        print(f"PDF successfully converted! Images saved in: {output_folder}")
        return image_paths

    def extract_text_from_image(self, image_path, output_file='extracted_text.txt'):
        try:
            if not os.path.exists(image_path):
                print(f"Error: Image file '{image_path}' not found!")
                return

            print(f"Processing image: {image_path}")

            result = self.ocr.predict(image_path)
            extracted_text = []

            if result and len(result) > 0:
                for line in result:
                    try:
                        if isinstance(line, list) and len(line) >= 2:
                            if isinstance(line[1], list) and len(line[1]) >= 2:
                                text = line[1][0]
                                confidence = line[1][1]
                            elif isinstance(line[1], str):
                                text = line[1]
                                confidence = 1.0
                            else:
                                text = str(line[1])
                                confidence = 1.0
                        elif isinstance(line, tuple) and len(line) >= 2:
                            text = line[1]
                            confidence = 1.0
                        else:
                            text = str(line)
                            confidence = 1.0

                        extracted_text.append(f"{text} (confidence: {confidence:.2f})")
                    except Exception as e:
                        print(f"Error processing line {line}: {e}")
                        extracted_text.append(f"Error processing line: {str(line)}")

            out_dir = os.path.dirname(output_file)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)

            with open(output_file, 'a', encoding='utf-8') as f:
                f.write("\n" + "=" * 70 + "\n")
                f.write(f"Text extracted from: {image_path}\n")
                f.write(f"Extraction time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("-" * 50 + "\n\n")

                if extracted_text:
                    for text in extracted_text:
                        f.write(text + "\n")
                else:
                    f.write("No text found in the image.\n")

            print(f"Text extraction completed for {image_path}")
            return result

        except Exception as e:
            print(f"Error processing image {image_path}: {str(e)}")
            return None

    def extract_json(self, reply: str):
        reply = reply.strip()
        reply = re.sub(r"^```(json)?", "", reply)
        reply = re.sub(r"```$", "", reply).strip()
        try:
            return json.loads(reply)
        except Exception:
            pass
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
        return {}

    def parse_date(self, date_str):
        if not date_str:
            return None
        for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%Y"):
            try:
                return datetime.strptime(date_str, fmt).date()
            except Exception:
                continue
        return None

    def validate_id(self, value, pattern):
        if not value:
            return None
        if pattern.search(value):
            return re.sub(r"\s+", "", value)
        return None

    def normalize_name(self, name):
        if not name:
            return ""
        name = re.sub(r'\s+', ' ', name.strip().lower())
        # Remove titles like Mr., Mrs., Ms., Miss, Shri, Smt.
        name = re.sub(r'^(mr\.?|mrs\.?|ms\.?|miss|shri|smt\.?)\s+', '', name)
        return name

    def names_match(self, name1, name2, threshold=0.8):
        if not name1 or not name2:
            return False
        
        norm_name1 = self.normalize_name(name1)
        norm_name2 = self.normalize_name(name2)
        
        if norm_name1 == norm_name2:
            return True
        
        words1 = set(norm_name1.split())
        words2 = set(norm_name2.split())
        
        if not words1 or not words2:
            return False
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        similarity = intersection / union if union > 0 else 0
        
        return similarity >= threshold

    def process_customer_page_with_llm(self, page_file, cleaned_ocr_text, aadhaar_candidates, pan_candidates, dl_candidates):
        prompt = f"""
You are an AI system extracting customer identity information from OCR text.

Rules:
- ONLY extract Government-issued IDs (Aadhaar, PAN, Driving License) from documents that clearly indicate they are issued by the GOVERNMENT (look for text like "Government of India").
- Ignore any IDs belonging to companies, banks, or other non-government entities.
- Output STRICT JSON only, no explanation.
- Focus on a SINGLE individual (the customer).
- If value not present, use empty string "".

Verified candidates:
- Aadhaar: {aadhaar_candidates}
- PAN: {pan_candidates}
- Driving License: {dl_candidates}

JSON schema:
{{
  "customer": {{
    "name": "",
    "dob": "",
    "gender": "",
    "address": "",
    "city": "",
    "state": ""
  }},
  "ids": [
    {{"id_type": "Aadhaar", "id_number": ""}},
    {{"id_type": "PAN", "id_number": ""}},
    {{"id_type": "Driving License", "id_number": ""}}
  ]
}}

OCR text from {page_file}:
{cleaned_ocr_text}

IMPORTANT:
- Only extract IDs from text blocks containing the phrase "Government of India".
- Ignore IDs from any other context (like company PANs or invoices).
- Return JSON only for a SINGLE individual.
"""

        return self._make_llm_call(prompt, page_file)

    def process_vehicle_page_with_llm(self, page_file, cleaned_ocr_text, vin_candidates, engine_candidates):
        prompt = f"""
You are an AI system extracting vehicle information and customer name from OCR text of a "Delivery Acknowledgement Note".

Rules:
- ONLY extract vehicle details and customer name from documents that clearly indicate "Delivery Acknowledgement Note".
- Output STRICT JSON only, no explanation.
- Focus on a SINGLE vehicle and the customer name associated with it.
- If value not present, use empty string "".

Verified candidates:
- VIN Numbers: {vin_candidates}
- Engine Numbers: {engine_candidates}

JSON schema:
{{
  "customer_name": "",
  "vehicle": {{
    "vin_number": "",
    "engine_number": "",
    "chassis_number": ""
  }}
}}

OCR text from {page_file}:
{cleaned_ocr_text}

IMPORTANT:
- VIN Number: Must be exactly 17 alphanumeric characters (A-H, J-N, P-R, Z, 0-9)
- Engine Number: Alphanumeric sequence between 7-12 characters
- Chassis Number: Often same as VIN Number or similar format
- Customer Name: Extract the name of the person receiving the vehicle from the delivery note
- Only extract from "Delivery Acknowledgement Note" context.
"""

        return self._make_llm_call(prompt, page_file)

    def _make_llm_call(self, prompt, page_file):
        retries = 3
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model="meta-llama/Meta-Llama-3-8B-Instruct",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600,
                    temperature=0,
                    top_p=1
                )
                reply = response.choices[0].message["content"]
                return self.extract_json(reply)
            except (ConnectionError, Timeout) as e:
                print(f"⚠️ API connection failed (attempt {attempt + 1}/{retries}): {e}")
                time.sleep(5)
        
        print(f"❌ Skipping {page_file} due to repeated API failures.")
        return {}

    def match_customer_to_vehicle(self, customers_data, vehicles_data):
        matched_records = []
        
        for vehicle_record in vehicles_data:
            vehicle_customer_name = vehicle_record.get("customer_name", "")
            vehicle_data = vehicle_record.get("vehicle", {})
            page_info = vehicle_record.get("page_info", {})
            
            if not vehicle_customer_name:
                print(f"⚠️ No customer name found in vehicle record: {vehicle_record}")
                continue
            
            matched_customer = None
            
            for customer_record in customers_data:
                customer_name = customer_record.get("customer", {}).get("name", "")
                
                if self.names_match(customer_name, vehicle_customer_name):
                    matched_customer = customer_record
                    print(f"✅ Matched vehicle to customer: '{vehicle_customer_name}' -> '{customer_name}'")
                    break
            
            if matched_customer:
                combined_record = {
                    "customer": matched_customer.get("customer", {}),
                    "ids": matched_customer.get("ids", []),
                    "vehicle": vehicle_data,
                    "customer_page": matched_customer.get("page_info", {}),
                    "vehicle_page": page_info
                }
                matched_records.append(combined_record)
            else:
                print(f"⚠️ No matching customer found for vehicle with customer name: '{vehicle_customer_name}'")
                combined_record = {
                    "customer": {"name": vehicle_customer_name},
                    "ids": [],
                    "vehicle": vehicle_data,
                    "customer_page": {},
                    "vehicle_page": page_info
                }
                matched_records.append(combined_record)
        
        return matched_records

    def insert_to_database(self, matched_record):
        """Insert a single matched customer-vehicle record into database"""
        cust = matched_record.get("customer", {})
        ids = matched_record.get("ids", [])
        vehicle = matched_record.get("vehicle", {})

        # Initialize customer ID flags and numbers
        aadhaar_number = pan_number = dl_number = None
        aadhaar_provided = pan_provided = dl_provided = False

        for id_obj in ids:
            id_type = id_obj.get("id_type")
            id_number = id_obj.get("id_number")
            if not id_number:
                continue

            if id_type == "Aadhaar":
                validated = self.validate_id(id_number, self.aadhaar_pattern)
                if validated:
                    aadhaar_number = validated
                    aadhaar_provided = True
            elif id_type == "PAN":
                validated = self.validate_id(id_number, self.pan_pattern)
                if validated:
                    pan_number = validated
                    pan_provided = True
            elif id_type == "Driving License":
                validated = self.validate_id(id_number, self.dl_pattern)
                if validated:
                    dl_number = validated
                    dl_provided = True

        # Process vehicle data (may be empty)
        vin_number = vehicle.get("vin_number", "") if vehicle else ""
        engine_number = vehicle.get("engine_number", "") if vehicle else ""
        chassis_number = vehicle.get("chassis_number", "") if vehicle else ""

        # Validate VIN number
        if vin_number and not self.vin_pattern.match(vin_number):
            print(f"Warning: Invalid VIN format: {vin_number}")
            vin_number = ""

        # Use VIN as chassis number if chassis is empty
        if not chassis_number and vin_number:
            chassis_number = vin_number

        try:
            # If Aadhaar is present, use ON CONFLICT upsert on aadhaar_number
            if aadhaar_number:
                self.cursor.execute("""
                    INSERT INTO customers 
                    (name, dob, gender, address, city, state,
                     aadhaar_provided, aadhaar_number,
                     pan_provided, pan_number,
                     dl_provided, dl_number,
                     vin_number, chassis_number, engine_number,
                     verification_status, verification_result)
                    VALUES (%s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, 'pending', NULL)
                    ON CONFLICT (aadhaar_number) DO UPDATE SET
                        name = COALESCE(EXCLUDED.name, customers.name),
                        dob = COALESCE(EXCLUDED.dob, customers.dob),
                        gender = COALESCE(EXCLUDED.gender, customers.gender),
                        address = COALESCE(EXCLUDED.address, customers.address),
                        city = COALESCE(EXCLUDED.city, customers.city),
                        state = COALESCE(EXCLUDED.state, customers.state),
                        aadhaar_provided = EXCLUDED.aadhaar_provided,
                        pan_provided = COALESCE(EXCLUDED.pan_provided, customers.pan_provided),
                        pan_number = COALESCE(EXCLUDED.pan_number, customers.pan_number),
                        dl_provided = COALESCE(EXCLUDED.dl_provided, customers.dl_provided),
                        dl_number = COALESCE(EXCLUDED.dl_number, customers.dl_number),
                        vin_number = COALESCE(EXCLUDED.vin_number, customers.vin_number),
                        chassis_number = COALESCE(EXCLUDED.chassis_number, customers.chassis_number),
                        engine_number = COALESCE(EXCLUDED.engine_number, customers.engine_number),
                        verification_status = 'pending',
                        verification_result = NULL
                    RETURNING customer_id
                """, (
                    cust.get("name"),
                    self.parse_date(cust.get("dob")),
                    cust.get("gender"),
                    cust.get("address"),
                    cust.get("city"),
                    cust.get("state"),
                    aadhaar_provided,
                    aadhaar_number,
                    pan_provided,
                    pan_number,
                    dl_provided,
                    dl_number,
                    vin_number if vin_number else None,
                    chassis_number if chassis_number else None,
                    engine_number if engine_number else None
                ))
            else:
                # No Aadhaar: just insert new record (vehicle fields may be NULL)
                self.cursor.execute("""
                    INSERT INTO customers 
                    (name, dob, gender, address, city, state,
                     aadhaar_provided, aadhaar_number,
                     pan_provided, pan_number,
                     dl_provided, dl_number,
                     vin_number, chassis_number, engine_number,
                     verification_status, verification_result)
                    VALUES (%s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, 'pending', NULL)
                    RETURNING customer_id
                """, (
                    cust.get("name"),
                    self.parse_date(cust.get("dob")),
                    cust.get("gender"),
                    cust.get("address"),
                    cust.get("city"),
                    cust.get("state"),
                    aadhaar_provided,
                    aadhaar_number,
                    pan_provided,
                    pan_number,
                    dl_provided,
                    dl_number,
                    vin_number if vin_number else None,
                    chassis_number if chassis_number else None,
                    engine_number if engine_number else None
                ))

            customer_id = self.cursor.fetchone()[0]
            self.conn.commit()
            print(f"Inserted/Updated customer_id: {customer_id} (name: {cust.get('name')})")
            return customer_id
        except Exception as e:
            print(f"Error inserting to database: {e}")
            self.conn.rollback()
            return None

    def cleanup_files(self, files_to_delete, folders_to_delete):
        """Clean up temporary files and folders"""
        for file_path in files_to_delete:
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"Deleted file: {file_path}")
            except Exception as e:
                print(f"Error deleting file {file_path}: {e}")
        
        for folder_path in folders_to_delete:
            try:
                if os.path.exists(folder_path):
                    shutil.rmtree(folder_path)
                    print(f"Deleted folder: {folder_path}")
            except Exception as e:
                print(f"Error deleting folder {folder_path}: {e}")

def process_pdf(pdf_path):
    """
    Main function to process a PDF file and extract structured data
    
    Args:
        pdf_path (str): Path to the PDF file
    
    Returns:
        dict: Structured data extracted from the PDF
    """
    processor = PDFProcessor()
    
    try:
        # Connect to database
        processor.connect_to_db()
        
        # Generate output paths
        pdf_basename = os.path.splitext(os.path.basename(pdf_path))[0]
        output_folder = f"{pdf_basename}_images"
        output_file = f"{pdf_basename}_extracted.txt"
        json_output = f"{pdf_basename}_key_values.json"
        
        # Convert PDF to images
        image_paths = processor.pdf_to_images(pdf_path, output_folder)
        
        # Extract text from each image
        for image_path in image_paths:
            processor.extract_text_from_image(image_path, output_file=output_file)
        
        # Read extracted text
        with open(output_file, "r", encoding="utf-8") as f:
            ocr_text = f.read()
        
        # Split into pages
        page_blocks = re.split(r"={70,}\nText extracted from: (.*?)\n", ocr_text)
        all_pages_data = {}
        customers_data = []
        vehicles_data = []
        
        # Process each page
        for i in range(1, len(page_blocks), 2):
            page_file = page_blocks[i]
            page_text = page_blocks[i + 1]
            
            # Extract rec_texts
            match = re.search(r"'rec_texts': \[(.*?)\]", page_text, re.DOTALL)
            rec_texts = [t.strip(" '\"\n") for t in match.group(1).split(",")] if match else []
            cleaned_ocr_text = "\n".join(rec_texts)
            
            page_key = page_file.split("/")[-1].replace(".png", "")
            page_info = {"page_key": page_key, "page_file": page_file}
            
            # Check if it's a government document (customer page)
            if "Government of India" in cleaned_ocr_text:
                print(f"📋 Processing customer document: {page_file}")
                
                # Extract customer ID candidates using regex
                aadhaar_candidates = list({processor.validate_id(num, processor.aadhaar_pattern) 
                                         for num in processor.aadhaar_pattern.findall(cleaned_ocr_text) 
                                         if processor.validate_id(num, processor.aadhaar_pattern)})

                pan_candidates = list({processor.validate_id(num, processor.pan_pattern) 
                                     for num in processor.pan_pattern.findall(cleaned_ocr_text) 
                                     if processor.validate_id(num, processor.pan_pattern)})

                dl_candidates = list({processor.validate_id(num, processor.dl_pattern) 
                                    for num in processor.dl_pattern.findall(cleaned_ocr_text) 
                                    if processor.validate_id(num, processor.dl_pattern)})
                
                primary_ids = aadhaar_candidates + pan_candidates + dl_candidates
                if primary_ids:
                    # Process customer page with LLM
                    page_data = processor.process_customer_page_with_llm(
                        page_file, cleaned_ocr_text, aadhaar_candidates, pan_candidates, dl_candidates
                    )
                    
                    if page_data:
                        page_data["page_info"] = page_info
                        all_pages_data[page_key] = {**page_data, "page_type": "customer"}
                        customers_data.append(page_data)
                        print(f"📄 Processed customer page {page_file}: {json.dumps(page_data, indent=2)}")
                else:
                    print(f"⚠️ No government ID found in {page_file}, skipping...")
            
            # Check if it's a delivery acknowledgement note (vehicle page)
            elif "Delivery Acknowledgement Note" in cleaned_ocr_text:
                print(f"🚗 Processing vehicle document: {page_file}")
                
                # Extract vehicle candidates using regex
                vin_candidates = list({match.group() for match in processor.vin_pattern.finditer(cleaned_ocr_text)})
                engine_candidates = list({match.group() for match in processor.engine_pattern.finditer(cleaned_ocr_text)})
                
                if vin_candidates or engine_candidates:
                    # Process vehicle page with LLM
                    page_data = processor.process_vehicle_page_with_llm(
                        page_file, cleaned_ocr_text, vin_candidates, engine_candidates
                    )
                    
                    if page_data:
                        page_data["page_info"] = page_info
                        all_pages_data[page_key] = {**page_data, "page_type": "vehicle"}
                        vehicles_data.append(page_data)
                        print(f"📄 Processed vehicle page {page_file}: {json.dumps(page_data, indent=2)}")
                else:
                    print(f"⚠️ No vehicle identifiers found in {page_file}, skipping...")
            
            else:
                print(f"⚠️ Page {page_file} does not match expected document types, skipping...")
        
        # Match customers to vehicles based on names
        matched_records = processor.match_customer_to_vehicle(customers_data, vehicles_data)

        # ALSO insert any customer pages that were extracted but not matched to vehicles
        # (Avoid duplicates: if a customer with Aadhaar was matched/inserted above via matched_records,
        # the ON CONFLICT clause will update instead of creating duplicates.)
        for customer_page in customers_data:
            # If customer_page already present in matched_records (matching by aadhaar or exact name),
            # skip here to avoid double-insert attempts. We check by aadhaar if present.
            already_present = False
            cust_ids = customer_page.get("ids", [])
            aadhaar_vals = [processor.validate_id(i.get("id_number"), processor.aadhaar_pattern) for i in cust_ids if i.get("id_number")]
            aadhaar_vals = [v for v in aadhaar_vals if v]
            if aadhaar_vals:
                # check if any matched_record has same aadhaar
                for mr in matched_records:
                    for id_obj in mr.get("ids", []):
                        if id_obj.get("id_type") == "Aadhaar" and processor.validate_id(id_obj.get("id_number"), processor.aadhaar_pattern) in aadhaar_vals:
                            already_present = True
                            break
                    if already_present:
                        break
            if not already_present:
                # Add this customer (no vehicle) as a matched_record with empty vehicle fields
                matched_records.append({
                    "customer": customer_page.get("customer", {}),
                    "ids": customer_page.get("ids", []),
                    "vehicle": {},
                    "customer_page": customer_page.get("page_info", {}),
                    "vehicle_page": {}
                })

        # Insert matched records into database
        inserted_customer_ids = []
        for matched_record in matched_records:
            customer_id = processor.insert_to_database(matched_record)
            if customer_id:
                matched_record["customer_id"] = customer_id
                inserted_customer_ids.append(customer_id)
        
        # Save JSON file
        final_output = {
            "pages_data": all_pages_data,
            "matched_records": matched_records,
            "customer_ids": inserted_customer_ids
        }
        
        with open(json_output, "w", encoding="utf-8") as f:
            json.dump(final_output, f, indent=2)
        
        print("✅ JSON saved and matched data inserted into PostgreSQL.")
        
        # Cleanup temporary files
        files_to_delete = [output_file]
        folders_to_delete = [output_folder]
        processor.cleanup_files(files_to_delete, folders_to_delete)
        
        return {
            "success": True,
            "pages_processed": len(all_pages_data),
            "customers_found": len(customers_data),
            "vehicles_found": len(vehicles_data),
            "matched_records": len(matched_records),
            "structured_data": final_output,
            "json_file": json_output
        }
        
    except Exception as e:
        print(f"❌ Error processing PDF: {e}")
        return {
            "success": False,
            "error": str(e)
        }
    
    finally:
        # Always close database connection
        processor.close_db_connection()


if __name__ == "__main__":
    # Test the pipeline
    test_pdf = "IdentityDocument1.pdf"
    if os.path.exists(test_pdf):
        result = process_pdf(test_pdf)
        print("Pipeline result:", result)
    else:
        print("Test PDF not found. Please provide a valid PDF path.")
