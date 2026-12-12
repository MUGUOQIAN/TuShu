import unittest

from ocr_engine import _map_business_card_fields


class LandlineLabelTest(unittest.TestCase):
    def test_landline_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "久协机械有限公司",
                "座机号：025-58881234",
                "手机：13800138000",
                "南京市中山路88号",
                "zhangwei@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["座机"], "025-58881234")
        self.assertEqual(result["邮箱"], "zhangwei@jiuxie.com")
        self.assertEqual(result["地址"], "南京市中山路88号")

    def test_landline_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "座机号：010-88886666", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["王强", "固话号：021-60542168", "上海市徐汇区漕溪北路88号"], "上海市徐汇区漕溪北路88号"),
            (["赵敏", "座机号码：0755-26668899", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
            (["陈晨", "固话号码：020-38881234", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])
                self.assertNotEqual(result["地址"], chunks[1])

    def test_company_name_containing_landline_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "江苏省座机号科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "江苏省座机号科技有限公司")
        self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "固话号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "固话号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_landline_number_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "王强",
                "座机号：025-58881234 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "座机号：025-58881234 南京市中山路88号")
        self.assertEqual(result["座机"], "025-58881234")

    def test_street_named_like_landline_label_is_kept(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "座机号路88号",
            ]
        )
        self.assertEqual(result["地址"], "座机号路88号")

    def test_plain_address_before_landline_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "地址：北京市朝阳区建国路88号",
                "固话号：010-88886666",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["座机"], "010-88886666")

    def test_landline_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "座机号：025-58881234",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["座机"], "025-58881234")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
