import unittest

from ocr_engine import _map_business_card_fields


class BoothLabelTest(unittest.TestCase):
    def test_booth_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "久协机械有限公司",
                "展位号：E3-A12",
                "手机：13800138000",
                "南京市中山路88号",
                "zhangwei@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["邮箱"], "zhangwei@jiuxie.com")
        self.assertEqual(result["地址"], "南京市中山路88号")

    def test_booth_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "展位号：E3-A12", "杭州市西湖区文三路100号"], "杭州市西湖区文三路100号"),
            (["王强", "展台号：B12", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["赵敏", "摊位号：西区-08", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
            (["陈晨", "铺位号：L2-16", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])

    def test_company_name_containing_booth_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "江苏省展位号科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "江苏省展位号科技有限公司")
        self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "展位号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "展位号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_booth_number_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "王强",
                "展位号：E3-A12 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "展位号：E3-A12 南京市中山路88号")

    def test_street_named_like_booth_label_is_kept(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "展位号路88号",
            ]
        )
        self.assertEqual(result["地址"], "展位号路88号")

    def test_plain_address_before_booth_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "地址：北京市朝阳区建国路88号",
                "展位号：E3-A12",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")

    def test_booth_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "展位号：E3-A12",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
