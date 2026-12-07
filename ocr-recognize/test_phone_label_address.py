import unittest

from ocr_engine import _map_business_card_fields


class PhoneLabelAddressTest(unittest.TestCase):
    def test_area_code_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "上海久协机械有限公司",
                "区号：021",
                "电话：021-58336688",
                "手机：13800138000",
                "上海市浦东新区世纪大道88号",
                "zhangwei@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "上海久协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["座机"], "021-58336688")
        self.assertEqual(result["邮箱"], "zhangwei@jiuxie.com")
        self.assertEqual(result["地址"], "上海市浦东新区世纪大道88号")

    def test_local_call_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "市话：58336688",
                "杭州市西湖区文三路100号",
            ]
        )
        self.assertEqual(result["地址"], "杭州市西湖区文三路100号")

    def test_company_name_containing_local_call_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "市话科技有限公司",
                "北京市海淀区中关村大街1号",
            ]
        )
        self.assertEqual(result["公司"], "市话科技有限公司")
        self.assertEqual(result["地址"], "北京市海淀区中关村大街1号")

    def test_area_code_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "王强",
                "区号：021 南京西路1号",
            ]
        )
        self.assertEqual(result["地址"], "区号：021 南京西路1号")

    def test_hutong_courtyard_number_is_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "东城区号院3号",
            ]
        )
        self.assertEqual(result["地址"], "东城区号院3号")

    def test_street_named_like_local_call_is_kept(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "市话路88号",
            ]
        )
        self.assertEqual(result["地址"], "市话路88号")

    def test_plain_address_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "地址：北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")


if __name__ == "__main__":
    unittest.main()
