import unittest

from ocr_engine import _map_business_card_fields


class ContactAddressLabelTest(unittest.TestCase):
    def test_email_address_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "上海久协机械有限公司",
                "邮箱地址：zhangwei@jiuxie.com",
                "手机：13800138000",
                "上海市浦东新区世纪大道88号",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "上海久协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["邮箱"], "zhangwei@jiuxie.com")
        self.assertEqual(result["地址"], "上海市浦东新区世纪大道88号")

    def test_website_address_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "网站地址：www.jiuxie.com",
                "杭州市西湖区文三路100号",
            ]
        )
        self.assertEqual(result["地址"], "杭州市西湖区文三路100号")
        self.assertEqual(result["姓名"], "李娜")

    def test_english_email_address_does_not_replace_address_line(self):
        result = _map_business_card_fields(
            [
                "John Smith",
                "Sales Manager",
                "Acme Inc",
                "Email Address: john.smith@acme.com",
                "Address: 123 Market Street, Shanghai",
            ]
        )
        self.assertEqual(result["姓名"], "John Smith")
        self.assertEqual(result["公司"], "Acme Inc")
        self.assertEqual(result["职位"], "Sales Manager")
        self.assertEqual(result["邮箱"], "john.smith@acme.com")
        self.assertEqual(result["地址"], "Address: 123 Market Street, Shanghai")

    def test_bilingual_email_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "王强",
                "E-mail地址：wangqiang@jiuxie.com",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["邮箱"], "wangqiang@jiuxie.com")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_web_address_does_not_replace_chinese_address(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "Web Address: https://jiuxie.com",
                "地址：南京西路1号",
            ]
        )
        self.assertEqual(result["地址"], "地址：南京西路1号")

    def test_city_note_on_website_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "网站地址：www.jiuxie.com（上海市）",
                "浦东新区世纪大道88号",
            ]
        )
        self.assertEqual(result["地址"], "浦东新区世纪大道88号")

    def test_email_label_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "邮箱地址：南京西路1号",
            ]
        )
        self.assertEqual(result["地址"], "邮箱地址：南京西路1号")

    def test_street_named_like_email_label_is_kept(self):
        result = _map_business_card_fields(
            [
                "周洋",
                "邮箱地址路88号",
            ]
        )
        self.assertEqual(result["地址"], "邮箱地址路88号")

    def test_postal_mailing_address_is_kept(self):
        result = _map_business_card_fields(
            [
                "吴迪",
                "邮寄地址：上海市南京路10号",
            ]
        )
        self.assertEqual(result["地址"], "邮寄地址：上海市南京路10号")

    def test_company_address_label_is_kept(self):
        result = _map_business_card_fields(
            [
                "郑爽",
                "公司地址：上海市南京路100号",
            ]
        )
        self.assertEqual(result["地址"], "公司地址：上海市南京路100号")

    def test_home_address_is_kept(self):
        result = _map_business_card_fields(
            [
                "John Smith",
                "Home Address: 88 Nanjing Road",
            ]
        )
        self.assertEqual(result["地址"], "Home Address: 88 Nanjing Road")

    def test_plain_email_label_without_address_word_keeps_street(self):
        result = _map_business_card_fields(
            [
                "钱进",
                "电子邮箱：qianjin@jiuxie.com",
                "上海市徐汇区漕溪北路88号",
            ]
        )
        self.assertEqual(result["邮箱"], "qianjin@jiuxie.com")
        self.assertEqual(result["地址"], "上海市徐汇区漕溪北路88号")

    def test_company_name_containing_website_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "网站地址科技有限公司",
                "北京市海淀区中关村大街1号",
            ]
        )
        self.assertEqual(result["公司"], "网站地址科技有限公司")
        self.assertEqual(result["地址"], "北京市海淀区中关村大街1号")


if __name__ == "__main__":
    unittest.main()
