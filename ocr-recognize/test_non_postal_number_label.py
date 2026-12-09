import unittest

from ocr_engine import _map_business_card_fields


class NonPostalNumberLabelTest(unittest.TestCase):
    def test_short_number_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "上海久协机械有限公司",
                "短号：612345",
                "手机：13800138000",
                "上海市浦东新区世纪大道88号",
                "zhangwei@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "上海久协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["座机"], "")
        self.assertEqual(result["邮箱"], "zhangwei@jiuxie.com")
        self.assertEqual(result["地址"], "上海市浦东新区世纪大道88号")

    def test_wechat_and_group_number_lines_do_not_replace_street(self):
        samples = [
            (["李娜", "服务号：jiuxie", "杭州市西湖区文三路100号"], "杭州市西湖区文三路100号"),
            (["王强", "订阅号：jiuxie_sub", "南京市玄武区中山东路1号"], "南京市玄武区中山东路1号"),
            (["赵敏", "群号：88886666", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["陈晨", "客服号：95588", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
            (["周洋", "集团短号：612345", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
            (["吴迪", "服务号码：400-800-1234", "成都市武侯区人民南路1号"], "成都市武侯区人民南路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)

    def test_company_name_containing_short_number_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "江苏省短号科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "江苏省短号科技有限公司")
        self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "短号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "短号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_short_number_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "王强",
                "短号：612345 南京西路1号",
            ]
        )
        self.assertEqual(result["地址"], "短号：612345 南京西路1号")

    def test_street_named_like_service_account_is_kept(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "服务号路88号",
            ]
        )
        self.assertEqual(result["地址"], "服务号路88号")

    def test_building_cluster_line_is_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "张江建筑群号楼",
            ]
        )
        self.assertEqual(result["姓名"], "赵敏")
        self.assertEqual(result["地址"], "张江建筑群号楼")

    def test_plain_address_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "地址：北京市朝阳区建国路88号",
                "短号：612345",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")


if __name__ == "__main__":
    unittest.main()
