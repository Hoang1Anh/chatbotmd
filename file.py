from typing import Any, Dict, List, Optional, Type, Union
import aiohttp
import requests
from langchain.callbacks.manager import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain.pydantic_v1 import BaseModel, Field
from langchain.tools import BaseTool
from datetime import datetime,timedelta
from src.logger import logger
from src.constants import MEDICAL_API,MEDIHOME_URL

def clean_record(record: Dict[Any, Any]) -> Dict[Any, Any]:
    """
    Keep only the relevant fields from the record
    Args:
        record: the information of patient
    Returns:

    """
    fields_to_delete = ["patient_ref_code", "examination_ref_code", "cause_of_examination", "examined_by"]
    image_fields_to_delete = ["image_links", "image_analyse_ref_code", "examination_ref_code"]
    test_fields_to_delete = ["test_code", "examination_code", "test_ref_code", "examination_ref_code", "action_code"]
    test_item_fields_to_delete = ["test_item_ref_code", "test_ref_code", "action_code"]
    drug_fields_to_delete = ["drug_ref_code", "examination_ref_code"]
    drug_item_fields_to_delete = ["drug_item_ref_code", "drug_ref_code", "unit_code", "supplies_code"]

    for field in fields_to_delete:
        record.pop(field, None)

    for image in record.get("image_analyse", []):
        for field in image_fields_to_delete:
            image.pop(field, None)

    for item in record.get("test", []):
        for field in test_fields_to_delete:
            item.pop(field, None)
        for test_item in item.get("test_items", []):
            for field in test_item_fields_to_delete:
                test_item.pop(field, None)

    for item in record.get("drugs", []):
        for field in drug_fields_to_delete:
            item.pop(field, None)
        for drug_item in item.get("drug_items", []):
            for field in drug_item_fields_to_delete:
                drug_item.pop(field, None)

    return record

def clean_health_index(data: Dict[str, Any]) -> Dict[str, Any]:
    filtered_data = {}
    
    patient_info = {
        # "patient_name": data["patient_record"]["patient_name"],
        # "patient_dob": data["patient_record"]["patient_dob"],
        # "patient_height": data["patient_record"]["patient_height"],
        # "patient_weight": data["patient_record"]["patient_weight"],
        # "patient_bmi": data["patient_record"]["patient_bmi"],
        "blood_group": data.get("patient_record", {}).get("blood_group") or "Không có thông tin"
    }
    filtered_data["patient_info"] = patient_info

    health_indicators = ["bp", "bs", "hb", "temp", "spo2", "bmi"]
    
    unit_name_mapping = {
        "BP_SYS": "Tâm thu",
        "BP_DIAS": "Tâm trương",
        "SPO2": "spo2",
        "TEMP": "nhiệt độ",
        "HB": "nhịp tim",
        "BSs": "glucose mg/DL",
        "BS_HbA1c": "glucose hba1c",
        "BS_mmolL": "glucose mmol/L"
    }
    
    def format_timestamp(timestamp: int) -> str:
        return datetime.fromtimestamp(timestamp / 1000).strftime("%Y-%m-%d %H:%M:%S")
    
    def map_unit_name(code: str) -> str:
        for prefix, mapped_name in unit_name_mapping.items():
            if code.startswith(prefix):
                return mapped_name
        return code  # Trả về code gốc nếu không tìm thấy ánh xạ
    
    for indicator in health_indicators:
        if indicator in data:
            filtered_data[indicator] = []
            for measurement in data[indicator]:
                filtered_measurement = {
                    "input_time": format_timestamp(measurement["input_time"])
                }
                
                if indicator == "bmi":
                    filtered_measurement.update({
                        "input_weight": measurement["input_weight"],
                        "input_height": measurement["input_height"],
                        "bmi": measurement["bmi"],
                        "status": measurement["status"]
                    })
                else:
                    filtered_measurement["patient_chronic_diseases"] = []
                    for chronic_disease in measurement.get("patient_chronic_diseases", []):
                        filtered_chronic_disease = {
                            "chronic_disease_unit_name": map_unit_name(chronic_disease["chronic_disease_template_code"]),
                            "normal_value_min": chronic_disease.get("normal_value_min", ""),
                            "normal_value_max": chronic_disease.get("normal_value_max", ""),
                            "input_value": chronic_disease["input_value"],
                            "status": chronic_disease.get("status", ""),
                            "unit": chronic_disease.get("unit", "")
                        }
                        filtered_chronic_disease = {k: v for k, v in filtered_chronic_disease.items() if v != ""}
                        filtered_measurement["patient_chronic_diseases"].append(filtered_chronic_disease)
                
                filtered_measurement = {k: v for k, v in filtered_measurement.items() if v}
                if len(filtered_measurement) > 1:  # Chỉ giữ lại nếu có nhiều hơn chỉ input_time
                    filtered_data[indicator].append(filtered_measurement)
    
    return filtered_data


def get_record_info(uid: Optional[str], token: Optional[str]) -> Optional[Dict[Any, Any]]:
    print("=> UID: ", uid)
    url = f"{MEDICAL_API}/{uid}?page_number=0&page_size=20"
    headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {token}"
        }
    resp = requests.get(headers=headers,url=url)
    
    if resp.status_code == 200:
        records = resp.json()
        records=records["content_page"]
        return [clean_record(record) for record in records]
    else:
        print("Error: ", resp.json())
        return None

async def get_record_info_async(uid: Optional[str], token: Optional[str]) -> Optional[Dict[Any, Any]]:
    print("=>uid async: ", uid)
    headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {token}"
        }
    async with aiohttp.ClientSession() as session:
        async with session.get(url=f"{MEDICAL_API}/{uid}?page_number=0&page_size=20",headers=headers) as resp:
            if resp.status == 200:
                records = await resp.json()
                records=records["content_page"]
                return [clean_record(record) for record in records]
            else:
                error_data = await resp.json()
                print("Error: ", error_data)
                return None


class RecordIndex(BaseModel):
    index: Optional[int] = Field(
        title="Số thứ tự record mà bệnh nhân muốn truy xuất.",
        description="Số thứ tự record mà bệnh nhân muốn truy xuất.",
    )
# gộp các class có name lại vào nhau dảm bảo vẫn giữ nguyên các chức năng
class MedicalRecordsSearch(BaseTool):
    name = "medical_records_search"
    description = """
    Công cụ tìm kiếm thông tin y tế toàn diện. Hỗ trợ các loại tìm kiếm sau:
    - drug: Thông tin các đơn thuốc đã được kê đơn qua các lần khám
    - diagnose: Danh sách chẩn đoán của bác sỹ qua các lần khám  
    - summary: Danh sách kết luận bệnh của bác sỹ qua các lần khám
    - hospital: Thông tin về bệnh viện và bác sỹ đã khám bệnh
    - history: Thông tin lịch sử khám bệnh đầy đủ
    """
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    def _retrieve_data(self, records: Optional[List[Dict]], search_type: str) -> Union[List, None]:
        if records is None:
            return None
            
        if search_type == "drug":
            return [
                {"date": record.get("date_of_examination"), "Danh sách đơn thuốc": record["drugs"]}
                for record in records
            ]
        elif search_type == "diagnose":
            return [
                {"date": record.get("date_of_examination"), "chẩn đoán": record["diagnose"]} 
                for record in records
            ]
        elif search_type == "summary":
            return [
                {"date": record.get("date_of_examination"), "kết luận bệnh": record["summary"]} 
                for record in records
            ]
        elif search_type == "hospital":
            return [
                {
                    "date": record.get("date_of_examination"),
                    "bác sỹ": record["examined_by_name"],
                    "bệnh viện": record["address"],
                }
                for record in records
            ]
        elif search_type == "history":
            return [
                {
                    "date": record.get("date_of_examination", "Không có thông tin"),
                    "bác sỹ": record.get("examined_by_name", "Không có thông tin"), 
                    "bệnh viện": record.get("address", "Không có thông tin"),
                    "chẩn đoán": record.get("diagnose", "Không có chẩn đoán"),
                    "kết luận": record.get("summary", "Không có kết luận"),
                }
                for record in records
            ]
        else:
            raise ValueError(f"Loại tìm kiếm không hợp lệ: {search_type}")

    def _run(
        self, 
        search_type: str,
        index: Optional[int] = None, 
        run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[List, None]:
        records = get_record_info(self.metadata.get("uid"), self.metadata.get("token"))
        return self._retrieve_data(records, search_type)

    async def _arun(
        self,
        search_type: str,
        index: Optional[int] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[List, None]:
        """Use the tool asynchronously."""
        records = await get_record_info_async(self.metadata.get("uid"), self.metadata.get("token"))
        return self._retrieve_data(records, search_type)



class DrugSearch(BaseTool):
    name = "drug"
    description = "Thông tin các đơn thuốc đã được kê đơn qua các lần khám"
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is not None:
            test_records = [
                {"date": record.get("date_of_examination"), "Danh sách đơn thuốc": record["drugs"]}
                for record in records
            ]
            return test_records
        else:
            return None

    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[List, None]:
        records = get_record_info(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[List, None]:
        """Use the tool asynchronously."""
        records = await get_record_info_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class DiagnoseSearch(BaseTool):
    name = "diagnose"
    description = "Danh sách chẩn đoán của bác sỹ qua các lần khám"
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[List[Dict]]) -> Union[List, None]:
        if records is not None:
            test_records = [
                {"date": record.get("date_of_examination"), "chẩn đoán": record["diagnose"]} for record in records
            ]
            return test_records
        else:
            return None

    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[List, None]:
        records = get_record_info(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[List, None]:
        """Use the tool asynchronously."""
        records = await get_record_info_async(self.metadata.get("uid"),self.metadata.get("token"))

        return self._retrieve_data(records)


class SummarySearch(BaseTool):
    name = "summary"
    description = "Danh sách kết luận bệnh của bác sỹ qua các lần khám"
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[List[Dict]]) -> Union[List, None]:
        if records is not None:
            test_records = [
                {"date": record.get("date_of_examination"), "kết luận bệnh": record["summary"]} for record in records
            ]
            return test_records
        else:
            return None

    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[List, None]:
        records = get_record_info(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[List, None]:
        """Use the tool asynchronously."""
        records = await get_record_info_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class HospitalSearch(BaseTool):
    name = "hospital"
    description = "Thông tin về bệnh viện và bác sỹ đã khám bệnh"
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[List[Dict]]) -> Union[List, None]:
        if records is not None:
            test_records = [
                {
                    "date": record.get("date_of_examination"),
                    "bác sỹ": record["examined_by_name"],
                    "bệnh viện": record["address"],
                }
                for record in records
            ]
            return test_records
        else:
            return None

    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[List, None]:

        records = get_record_info(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[List, None]:
        """Use the tool asynchronously."""
        records = await get_record_info_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class HistorySearch(BaseTool):
    name = "history"
    description = "Thông tin lịch sử khám bệnh"
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[List[Dict]]) -> Union[List, None]:
        if records is not None:
            test_records = [
                {
                    "date": record.get("date_of_examination", "Không có thông tin"),
                    "bác sỹ": record.get("examined_by_name", "Không có thông tin"), 
                    "bệnh viện": record.get("address", "Không có thông tin"),
                    "chẩn đoán": record.get("diagnose", "Không có chẩn đoán"),
                    "kết luận": record.get("summary", "Không có kết luận"),
                }
                for record in records
            ]
            return test_records
        else:
            return None

    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[List, None]:
        records = get_record_info(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[List, None]:
        """Use the tool asynchronously."""
        records = await get_record_info_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)



def get_health_index(uid: str, token:str):
    print("request UID: ", uid)
    url = f"{MEDIHOME_URL}/patient/patient-chronic/get-all-by-patient-record-code/{uid}"

    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

    params = {
        "to": to_date,
        "from": from_date
    }   
    headers = {
        "accept": "application/json",
        "Authorization": f"Bearer {token}"
    }

    response = requests.request("GET", url,
                                headers=headers,
                                params=params)
    if response.status_code == 200:
        _resp = response.json()
        return clean_health_index(_resp)
    else:
        print("error:", response.json())
        return None

async def get_health_index_async(uid: Optional[str], token: Optional[str]) -> Optional[Dict[Any, Any]]:
    async with aiohttp.ClientSession() as session:
        url = f"{MEDIHOME_URL}/patient/patient-chronic/get-all-by-patient-record-code/{uid}"

        to_date = datetime.now().strftime("%Y-%m-%d")
        from_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")

        params = {
            "to": to_date,
            "from": from_date
        }   
        headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {token}"
        }
        async with session.get(url, params=params, headers=headers) as resp:
            if resp.status == 200:
                records = await resp.json()
                return clean_health_index(records)
            else:
                print("error 2:", await resp.json())
                return None
            

# class HealthIndexSearch(BaseTool):
#     name = "health_index"
#     description = (
#         "Sử dụng để tra cứu chỉ số sức khỏe của bệnh nhân bao gồm:"
#         "Nhịp tim, nhiệt độ cơ thể, huyết áp, nhịp thở, chiều cao, cân nặng, SPO2"
#     )
#     args_schema: Type[BaseModel] = RecordIndex
#     return_direct: bool = False

#     @staticmethod
#     def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
#         if records is None:
#             return None
#         records= rename_patient_fields(records)
#         return records


#     def _run(
#             self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
#     ) -> Union[Dict, None]:
#         record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
#         return self._retrieve_data(record)

#     async def _arun(
#             self,
#             index: Optional[int] = None,
#             run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
#     ) -> Union[Dict, None]:
#         """Use the tool asynchronously."""
#         records = await get_health_index_async(self.metadata.get("uid"), self.metadata.get("token"))
#         logger.info(f"Raw health index data: {records}")
#         result = self._retrieve_data(records)
#         logger.info(f"Processed health index data: {result}")
#         return result
    
class BMIIndexSearch(BaseTool):
    name = "bmi_index"
    description = (
        "Sử dụng để tra cứu lịch sử chỉ số bmi của bệnh nhân"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        records_filter=filter_patient_data(records, "bmi")
        records= rename_patient_fields(records_filter)
        return records

    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_health_index_async(self.metadata.get("uid"),self.metadata.get("token"))
        
        return self._retrieve_data(records)

class BPIndexSearch(BaseTool):
    name = "bp_index"
    description = (
        "Sử dụng để tra cứu lịch sử chỉ số huyết áp của bệnh nhân"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        records_filter=filter_patient_data(records, "bp")
        records= rename_patient_fields(records_filter)
        return records


    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_health_index_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class BSIndexSearch(BaseTool):
    name = "bs_index"
    description = (
        "Sử dụng để tra cứu lịch sử chỉ số đường huyết của bệnh nhân"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        records_filter=filter_patient_data(records, "bs")
        records= rename_patient_fields(records_filter)
        return records


    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_health_index_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class HBIndexSearch(BaseTool):
    name = "hb_index"
    description = (
        "Sử dụng để tra cứu lịch sử chỉ số nhịp tim của bệnh nhân"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        records_filter=filter_patient_data(records, "hb")
        records= rename_patient_fields(records_filter)
        return records


    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_health_index_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class TempIndexSearch(BaseTool):
    name = "temp_index"
    description = (
        "Sử dụng để tra cứu chỉ số nhiệt độ của bệnh nhân"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        records_filter=filter_patient_data(records, "temp")
        records= rename_patient_fields(records_filter)
        return records


    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_health_index_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


class SPo2IndexSearch(BaseTool):
    name = "spo2_index"
    description = (
        "Sử dụng để tra cứu độ bão hòa oxi trong máu của bệnh nhân"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        records_filter=filter_patient_data(records, "spo2")
        records= rename_patient_fields(records_filter)
        return records


    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_health_index(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_health_index_async(self.metadata.get("uid"),self.metadata.get("token"))
        return self._retrieve_data(records)


def get_partner() -> Optional[Dict[Any, Any]]:
    url = f"{MEDIHOME_URL}/auth/site/get-list?page_number=0&page_size=100"

    response = requests.request("GET", url)
    if response.status_code == 200:
        _resp = response.json()
        return clean_partner_response(_resp)
    else:
        print("error get_partner:", response.json())
        return None

async def get_partner_async() -> Optional[Dict[Any, Any]]:
    async with aiohttp.ClientSession() as session:
        url = f"{MEDIHOME_URL}/auth/site/get-list?page_number=0&page_size=100"
        async with session.get(url) as resp:
            if resp.status == 200:
                records = await resp.json()
                return clean_partner_response(records)
            else:
                print("error get_partner async:", await resp.json())
                return None

class PartnerSearch(BaseTool):
    name = "partner_index"
    description = (
        "Sử dụng để tra cứu các đơn vị hợp tác của 365Medihome"
    )
    args_schema: Type[BaseModel] = RecordIndex
    return_direct: bool = False

    @staticmethod
    def _retrieve_data(records: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if records is None:
            return None
        return records


    def _run(
            self, index: Optional[int] = None, run_manager: Optional[CallbackManagerForToolRun] = None
    ) -> Union[Dict, None]:
        record= get_partner()
        return self._retrieve_data(record)

    async def _arun(
            self,
            index: Optional[int] = None,
            run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> Union[Dict, None]:
        """Use the tool asynchronously."""
        records = await get_partner_async()
        return self._retrieve_data(records)


def rename_patient_fields(data):
    field_mapping = {
        'patient_info': 'Thông tin bệnh nhân',
        'bmi': 'BMI',
        'bp': 'Huyết áp',
        'bs': 'Đường huyết',
        'hb': 'Nhịp tim',
        'temp': 'Nhiệt độ',
        'spo2': 'Độ bão hòa oxy trong máu',
        'patient_chronic_diseases': 'Giá trị kết quả',
        'input_time':'Thời gian đo',
        'chronic_disease_unit_name':'Đơn vị đo',
        'status':'Trạng thái',
        'input_value':'Giá trị đo'
    }

    def rename_keys(obj):
        if isinstance(obj, dict):
            return {field_mapping.get(k, k): rename_keys(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [rename_keys(item) for item in obj]
        else:
            return obj

    return rename_keys(data)


def filter_patient_data(data, parameter):
    valid_parameters = ['bp', 'bs', 'temp', 'hb', 'spo2', 'bmi']
    
    if parameter not in valid_parameters:
        raise ValueError(f"Invalid parameter. Please choose from: {', '.join(valid_parameters)}")
    
    filtered_data = {
        'patient_info': data.get('patient_info', {}),
    }
    
    if parameter in data and data[parameter]:
        filtered_data[parameter] = data[parameter]
    else:
        filtered_data[parameter] = []
    
    return rename_patient_fields(filtered_data)

def clean_partner_response(response):
    partners = []
    if 'content_page' in response:
        for partner in response['content_page']:
            partner_info = {
                'Tên': partner.get('name', ''),
                'Địa chỉ': partner.get('address', ''),
                'Số điện thoại': partner.get('phone', '')
            }
            partners.append(partner_info)
    return partners
